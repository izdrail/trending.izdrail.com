from datetime import datetime, timedelta

from fastapi.testclient import TestClient

from app.db.repository import save_result
from app.factory import create_app
from app.providers.dto import CollectionResult, MetricType, Signal
from app.services.rollup import rollup_recent

NOW = datetime.utcnow().replace(minute=0, second=0, microsecond=0)


def seed(db, kw, vals, provider="wikipedia", geo=None, category=None, metric="pageviews"):
    sigs = [Signal(provider=provider, keyword=kw, metric_name=metric, metric_type=MetricType.MEASURED, value=v,
                   captured_at=NOW - timedelta(days=len(vals) - 1 - i), geo=geo, category=category)
            for i, v in enumerate(vals)]
    save_result(db, CollectionResult(signals=sigs))


def client():
    return TestClient(create_app(start_scheduler=False))


def test_rollup_idempotent(db):
    seed(db, "alpha", [1, 2, 3])
    a = rollup_recent(db, NOW)
    b = rollup_recent(db, NOW)
    assert a == b and a["day"] == 3


def test_trending_rising_declining(db):
    seed(db, "Rising Topic", [10, 10, 10, 40, 60, 80, 100], category="technology")
    seed(db, "Falling Topic", [100, 90, 80, 30, 20, 10, 5], category="sports")
    seed(db, "Flat Topic", [50] * 7, category="technology")
    rollup_recent(db, NOW)
    with client() as c:
        rising = c.get("/api/v2/rising?range=7d").json()
        names = [i["topic"] for i in rising["data"]]
        assert names[0] == "Rising Topic" and "Falling Topic" not in names
        assert rising["data"][0]["metric_type"] == "derived" and rising["data"][0]["rank"] == 1
        dec = c.get("/api/v2/declining?range=7d").json()["data"]
        assert dec[0]["topic"] == "Falling Topic"
        tr = c.get("/api/v2/trending?range=7d&category=technology").json()
        assert {i["topic"] for i in tr["data"]} == {"Rising Topic", "Flat Topic"}
        assert "generated_at" in tr["meta"] and tr["meta"]["category"] == "technology"


def test_unknown_category_rejected(db):
    with client() as c:
        assert c.get("/api/v2/trending?category=nope").status_code == 422
        assert c.get("/api/v2/trending?range=5y").status_code == 422


def test_geo_filter(db):
    seed(db, "Geo Topic", [1, 2, 3, 4], geo="US")
    seed(db, "Other Topic", [1, 2, 3, 4], geo="GB")
    rollup_recent(db, NOW)
    with client() as c:
        us = [i["topic"] for i in c.get("/api/v2/trending?geo=US").json()["data"]]
        assert us == ["Geo Topic"]
        ww = {i["topic"] for i in c.get("/api/v2/trending").json()["data"]}
        assert ww == {"Geo Topic", "Other Topic"}
        geos = [g["code"] for g in c.get("/api/v2/geos").json()["data"]]
        assert geos == ["WW", "GB", "US"]


def test_history_and_unknown_keyword(db):
    seed(db, "Hist Topic", [1, 2, 3, 4, 5])
    rollup_recent(db, NOW)
    with client() as c:
        r = c.get("/api/v2/keyword/hist topic/history?range=7d").json()
        s = r["data"]["series"][0]
        assert r["meta"]["known"] and s["provider"] == "wikipedia" and s["metric_type"] == "measured"
        assert [p[1] for p in s["points"]] == [1, 2, 3, 4, 5]
        u = c.get("/api/v2/keyword/never-seen/history").json()
        assert u["data"]["series"] == [] and u["meta"]["known"] is False


def test_compare_normalised_and_validation(db):
    seed(db, "A Topic", [10, 20, 40])
    seed(db, "B Topic", [100, 50, 25])
    rollup_recent(db, NOW)
    with client() as c:
        d = c.get("/api/v2/compare?keywords=A Topic,B Topic,Ghost").json()["data"]
        assert d["missing"] == ["Ghost"]
        a = next(s for s in d["series"] if s["keyword"] == "A Topic")
        assert max(p[1] for p in a["points"]) == 100.0
        assert c.get("/api/v2/compare?keywords=only").status_code == 422


def test_categories_endpoint(db):
    with client() as c:
        d = c.get("/api/v2/categories").json()["data"]
        assert len(d) == 16 and {"slug": "ai", "name": "Artificial Intelligence"} in d


def test_scores_differ_presence_only_metrics_rank_inverted_and_news_volume_without_q(db):
    from datetime import datetime
    from fastapi.testclient import TestClient
    from app.db.repository import save_result
    from app.factory import create_app
    from app.providers.dto import CollectionResult, MetricType, Signal
    from app.services import trends_query as tq
    from app.services.rollup import rollup_recent
    now = datetime.utcnow()
    sigs = [Signal(provider="producthunt", keyword=f"Launch {i}", metric_name="launches", metric_type=MetricType.MEASURED,
                   value=1.0, captured_at=now) for i in range(4)]
    sigs += [Signal(provider="hackernews", keyword="Big story", metric_name="points", metric_type=MetricType.MEASURED, value=2000, captured_at=now),
             Signal(provider="hackernews", keyword="Small story", metric_name="points", metric_type=MetricType.MEASURED, value=50, captured_at=now),
             Signal(provider="reddit", keyword="Top post", metric_name="rank", metric_type=MetricType.MEASURED, value=1, captured_at=now),
             Signal(provider="reddit", keyword="Bottom post", metric_name="rank", metric_type=MetricType.MEASURED, value=25, captured_at=now)]
    save_result(db, CollectionResult(signals=sigs))
    rollup_recent(db, now)
    by = {i["topic"]: i["score"] for i in tq.ranked_topics(db, "7d", None, None, "trending", 50)}
    assert by["Big story"] > by["Small story"] and by["Top post"] > by["Bottom post"]
    assert by["Launch 0"] < by["Big story"] and len({by[f"Launch {i}"] for i in range(4)}) == 1
    c = TestClient(create_app())
    r = c.get("/api/v2/news/volume?range=7d")
    assert r.status_code == 200 and "points" in r.json()["data"] and "series" in r.json()["data"]


def test_rising_ignores_tiny_baseline_and_too_short_series(db):
    from datetime import datetime, timedelta
    from app.db.repository import save_result
    from app.providers.dto import CollectionResult, MetricType, Signal
    from app.services import trends_query as tq
    from app.services.rollup import rollup_recent
    now = datetime.utcnow()

    def series(kw, vals):
        return [Signal(provider="p", keyword=kw, metric_name="m", metric_type=MetricType.MEASURED, value=v,
                       captured_at=now - timedelta(days=len(vals) - 1 - i)) for i, v in enumerate(vals)]
    sigs = series("Real mover", [50, 50, 50, 100, 100, 100]) + series("Noise", [0.01, 0.01, 0.01, 100, 100, 100]) + series("Short", [1, 100])
    save_result(db, CollectionResult(signals=sigs))
    rollup_recent(db, now)
    names = [i["topic"] for i in tq.ranked_topics(db, "7d", None, None, "rising", 20)]
    assert "Real mover" in names and "Noise" not in names and "Short" not in names
