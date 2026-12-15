"""Live keyword news search: stored-first, live fetch under 10 hits, cache, rate limit, partial failure."""
import httpx
import pytest
from fastapi.testclient import TestClient

from app.db.models import ArticleRow
from app.factory import create_app
from app.providers.http import HttpClient
from app.services import news_live
from tests.test_google_providers import NEWS_RSS, _nosleep

GDELT_JSON = {"articles": [{"url": "https://x.example/storm", "title": "Storm batters coast", "seendate": "20261203T093000Z",
                            "domain": "x.example", "language": "English", "sourcecountry": "UK"}]}


@pytest.fixture()
def client(monkeypatch, db):
    news_live.reset_state()
    seen = []
    mode = {"gdelt": "ok", "google": "ok"}

    def handler(req):
        seen.append(str(req.url))
        if "gdeltproject" in req.url.host:
            return httpx.Response(200, json=GDELT_JSON) if mode["gdelt"] == "ok" else httpx.Response(429, text="slow down")
        return httpx.Response(200, text=NEWS_RSS) if mode["google"] == "ok" else httpx.Response(503, text="down")

    monkeypatch.setattr(news_live, "make_client", lambda: HttpClient(transport=httpx.MockTransport(handler), sleep=_nosleep, retries=0))
    monkeypatch.setattr(news_live, "GDELT_GAP", 0.0)
    c = TestClient(create_app())
    c.seen, c.mode = seen, mode
    yield c
    news_live.reset_state()


def search(c, **kw):
    return c.post("/api/v2/news/search", json={"q": "storm", "range": "12m", **kw}, headers={"x-requested-with": "fetch"})


def test_few_stored_hits_fetch_live_and_store_with_keyword(client, db):
    r = search(client)
    assert r.status_code == 200
    body = r.json()
    live = body["meta"]["live"]
    assert live["ran"] and live["new"] >= 3 and live["sources"]["google_news"].startswith("ok") and live["sources"]["gdelt"].startswith("ok")
    titles = " ".join(i["title"] for i in body["data"])
    assert "Storm batters coast" in titles and "storm" in titles.lower()
    rows = db.query(ArticleRow).filter(ArticleRow.keyword == "storm").all()
    assert rows and {x.provider for x in rows} == {"google_news", "gdelt"}
    assert any("q=storm" in u for u in client.seen)


def test_cached_per_keyword_for_15_minutes(client):
    search(client)
    n = len(client.seen)
    second = search(client).json()["meta"]["live"]
    assert second["cached"] is True and len(client.seen) == n
    assert search(client, refresh=True).json()["meta"]["live"]["cached"] is True  # refresh still honours the cache


def test_enough_stored_results_skip_live(client, db):
    from datetime import datetime
    for i in range(12):
        db.add(ArticleRow(url=f"https://s.example/{i}", provider="google_news", title=f"Storm story {i}", source=f"S{i}",
                          published_at=datetime.utcnow(), keyword="storm"))
    db.commit()
    live = search(client).json()["meta"]["live"]
    assert live["ran"] is False and live["stored"] == 12 and not client.seen


def test_one_source_failing_still_returns_the_other(client):
    client.mode["gdelt"] = "429"
    body = search(client).json()
    live = body["meta"]["live"]
    assert live["sources"]["gdelt"].startswith("error") and live["sources"]["google_news"].startswith("ok")
    assert body["data"]


def test_total_failure_is_not_cached(client):
    client.mode.update(gdelt="429", google="503")
    first = search(client)
    assert first.status_code == 200 and first.json()["data"] == []
    client.mode.update(gdelt="ok", google="ok")
    again = search(client).json()["meta"]["live"]
    assert again["ran"] and again["cached"] is False and again["new"] > 0


def test_rate_limit_returns_429_with_retry_after(client, monkeypatch):
    monkeypatch.setattr(news_live, "RATE_MAX", 2)
    assert search(client, q="alpha").status_code == 200
    assert search(client, q="beta").status_code == 200
    r = search(client, q="gamma")
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1


def test_validation_and_get_live_flag(client):
    assert client.post("/api/v2/news/search", json={"q": ""}, headers={"x-requested-with": "fetch"}).status_code == 422
    assert client.post("/api/v2/news/search", json={"q": "x", "range": "9y"}, headers={"x-requested-with": "fetch"}).status_code == 422
    plain = client.get("/api/v2/news", params={"q": "storm", "range": "12m"}).json()
    assert "live" not in plain["meta"] and not client.seen          # default GET never goes out
    live = client.get("/api/v2/news", params={"q": "storm", "range": "12m", "live": "true"}).json()
    assert live["meta"]["live"]["ran"] and live["data"]


def test_keyword_is_normalised_and_capped():
    assert news_live.clean_keyword("  storm   surge \n") == "storm surge"
    assert len(news_live.clean_keyword("a" * 500)) == news_live.MAX_KEYWORD_LEN



def test_news_detail_returns_stored_summary_and_404(client, db):
    row = ArticleRow(url="https://news.example/space", provider="gdelt", title="First telescope images",
                     source="NASA", summary="Stored summary", category="science")
    db.add(row)
    db.commit()
    response = client.get(f"/api/v2/news/articles/{row.id}")
    assert response.status_code == 200
    assert response.json()["article"]["summary"] == "Stored summary"
    assert response.json()["article"]["category"] == "science"
    assert client.get(f"/api/v2/news/articles/{row.id + 999}").status_code == 404
