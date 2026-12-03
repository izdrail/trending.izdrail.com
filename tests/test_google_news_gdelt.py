import asyncio
from datetime import datetime, timedelta

import httpx
from fastapi.testclient import TestClient

from app.db.models import ProviderRun, SignalRow
from app.db.repository import save_result
from app.factory import create_app
from app.providers.base import CollectContext
from app.providers.dto import Article, CollectionResult, MetricType, Signal
from app.providers.http import HttpClient
from tests.test_google_providers import NEWS_RSS, ctx_for, run


def test_google_news_provider_topics_and_search():
    from app.providers.impl.google_news import GoogleNewsProvider, TOPICS
    seen = []

    def h(req):
        seen.append(str(req.url))
        return httpx.Response(200, text=NEWS_RSS)

    res = run(GoogleNewsProvider().collect(ctx_for(h, geos=["GB"], keywords=["storm"])))
    assert len(seen) == 1 + len(TOPICS) + 1
    assert any("q=storm" in u and "when%3A7d" in u for u in seen)
    assert all(a.source for a in res.articles) and {a.country for a in res.articles} == {"GB"}
    tech = [a for a in res.articles if a.category == "technology"]
    assert tech and tech[0].language == "en"


def test_gdelt_provider_volume_and_articles():
    from app.providers.impl.gdelt import GdeltProvider

    def h(req):
        if req.url.params["mode"] == "timelinevol":
            return httpx.Response(200, json={"timeline": [{"series": "Volume", "data": [{"date": "20261203T100000Z", "value": 0.42}]}]})
        return httpx.Response(200, json={"articles": [{"url": "https://x.example/a", "title": "T", "seendate": "20261203T093000Z",
                                                      "domain": "x.example", "language": "English", "sourcecountry": "UK"}]})

    p = GdeltProvider()

    async def nosleep(_):
        return None

    p.sleep = nosleep
    res = run(p.collect(ctx_for(h, keywords=["storm"])))
    s = res.signals[0]
    assert s.metric_type == MetricType.MEASURED and s.value == 0.42 and s.captured_at == datetime(2026, 12, 3, 10)
    assert res.articles[0].source == "x.example"
    assert run(p.collect(ctx_for(h, keywords=[]))).item_count == 0


def _seed(db):
    now = datetime.utcnow()
    arts = [
        Article(provider="google_news", url="https://a/1", title="Big storm hits UK coast", source="Guardian", published_at=now - timedelta(hours=2), country="GB", language="en", category="science", keyword="storm"),
        Article(provider="google_news", url="https://a/2", title="Storm hits UK coast hard", source="Sky News", published_at=now - timedelta(hours=1), country="GB", language="en", category="science", keyword="storm"),
        Article(provider="google_news", url="https://a/3", title="Markets rally on rate cut", source="Reuters", published_at=now - timedelta(hours=3), country="US", language="en", category="business"),
        Article(provider="google_news", url="https://a/4", title="Big storm hits UK coast", source="Guardian", published_at=now - timedelta(hours=2), country="US", language="en", category="science"),  # duplicate via other geo feed
        Article(provider="google_news", url="https://a/5", title="Old news", source="X", published_at=now - timedelta(days=40), country="GB", language="en"),
    ]
    save_result(db, CollectionResult(articles=arts, signals=[
        Signal(provider="gdelt", keyword="storm", metric_name="news_volume_pct", metric_type=MetricType.MEASURED, value=0.3, captured_at=now - timedelta(hours=5))]))
    db.add(ProviderRun(provider="google_news", started_at=now, finished_at=now, status="ok", items=5))
    db.commit()


def test_news_endpoints(db):
    from app.providers import registry
    registry.discover()
    _seed(db)
    with TestClient(create_app(start_scheduler=False)) as c:
        r = c.get("/api/v2/news").json()
        titles = [i["title"] for i in r["data"]]
        assert "Old news" not in titles and len(titles) == 2  # 7d window, dedupe, cluster of the two storm stories
        storm = next(i for i in r["data"] if "storm" in i["title"].lower())
        assert storm["cluster_size"] == 2 and storm["publishers"] == ["Guardian", "Sky News"]
        src = {s["provider"]: s for s in r["meta"]["sources"]}
        assert src["google_news"]["freshness"] == "fresh" and src["gdelt"]["freshness"] == "never"
        assert [i["source"] for i in c.get("/api/v2/news?geo=US&category=business").json()["data"]] == ["Reuters"]
        assert len(c.get("/api/v2/news?range=90d").json()["data"]) == 3
        assert c.get("/api/v2/news?q=markets").json()["data"][0]["title"].startswith("Markets")
        assert c.get("/api/v2/news?sort=trending").json()["data"][0]["cluster_size"] == 2
        assert c.get("/api/v2/news?lang=fr").json()["data"] == []
        assert c.get("/api/v2/news?category=nope").status_code == 422
        d = (datetime.utcnow() - timedelta(days=41)).date().isoformat()
        assert len(c.get(f"/api/v2/news?from={d}&to={(datetime.utcnow() - timedelta(days=39)).date().isoformat()}").json()["data"]) == 1

        rel = c.get(f"/api/v2/news/{storm['id']}/related").json()["data"]
        assert rel["same_story"] and rel["same_story"][0]["source"] in ("Guardian", "Sky News")
        assert c.get("/api/v2/news/99999/related").status_code == 404

        vol = c.get("/api/v2/news/volume?q=storm&range=7d").json()
        kinds = {s["provider"]: s["metric_type"] for s in vol["data"]["series"]}
        assert kinds == {"gdelt": "measured", "stored_articles": "derived"}
        assert c.get("/api/v2/news/volume?q=zzz").json()["data"]["series"] == []
        cats = c.get("/api/v2/news/topics/categories").json()["data"]
        assert {x["slug"]: x["articles"] for x in cats}["business"] == 1
