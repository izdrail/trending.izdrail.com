from datetime import datetime, timedelta

from fastapi.testclient import TestClient

from app.db.models import ArticleRow
from app.factory import create_app
from app.services.news import list_titles, title_sources

NOW = datetime(2026, 12, 4, 10, 0, 0)


def seed(db):
    rows = [
        ArticleRow(url="https://a.test/1", provider="google_news", title="Alpha story", source="BBC",
                   category="technology", keyword="alpha", published_at=NOW - timedelta(hours=1)),
        ArticleRow(url="https://a.test/2", provider="google_news", title="Beta story", source="CNN",
                   category="sports", keyword="beta", published_at=NOW - timedelta(hours=2)),
        ArticleRow(url="https://a.test/3", provider="gdelt", title="Gamma story", source="BBC",
                   category="technology", keyword="gamma", published_at=NOW - timedelta(hours=3)),
    ]
    db.add_all(rows)
    db.commit()


def client():
    return TestClient(create_app(start_scheduler=False))


def test_list_titles_sort_and_filter(db):
    seed(db)
    total, items = list_titles(db, sort="title", direction="asc")
    assert total == 3
    assert [i["title"] for i in items] == ["Alpha story", "Beta story", "Gamma story"]
    total, items = list_titles(db, source="BBC", sort="published", direction="asc")
    assert total == 2
    assert [i["title"] for i in items] == ["Gamma story", "Alpha story"]
    total, items = list_titles(db, q="beta")
    assert total == 1 and items[0]["source"] == "CNN"


def test_title_sources(db):
    seed(db)
    srcs = title_sources(db)
    assert srcs[0] == {"source": "BBC", "articles": 2}
    assert {s["source"] for s in srcs} == {"BBC", "CNN"}


def test_titles_endpoint(db):
    seed(db)
    with client() as c:
        r = c.get("/api/v2/news/titles?sort=title&direction=desc")
        assert r.status_code == 200
        body = r.json()
        assert body["data"]["total"] == 3
        assert [i["title"] for i in body["data"]["items"]] == ["Gamma story", "Beta story", "Alpha story"]
        r = c.get("/api/v2/news/titles?source=BBC")
        assert r.json()["data"]["total"] == 2
        r = c.get("/api/v2/news/titles?sort=bogus")
        assert r.status_code == 422


def test_titles_sources_endpoint(db):
    seed(db)
    with client() as c:
        r = c.get("/api/v2/news/titles/sources")
        assert r.status_code == 200
        data = r.json()["data"]
        assert data[0]["source"] == "BBC" and data[0]["articles"] == 2
