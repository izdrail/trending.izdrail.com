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


def seed_empty_cat(db):
    db.add_all([
        ArticleRow(url="https://a.test/4", provider="gdelt", title="Delta story", source="CNN",
                   category=None, keyword="d", published_at=NOW - timedelta(hours=4)),
        ArticleRow(url="https://a.test/5", provider="gdelt", title="Eps story", source="CNN",
                   category="", keyword="e", published_at=NOW - timedelta(hours=5)),
    ])
    db.commit()


def test_category_sort_empty_last_and_filter(db):
    from app.services.news import title_categories
    seed(db)
    seed_empty_cat(db)
    for direction in ("asc", "desc"):
        _, items = list_titles(db, sort="category", direction=direction)
        cats = [i["category"] for i in items]
        assert cats[:3] and all(c for c in cats[:3]), cats
        assert not any(cats[3:]) and len(cats) == 5
    _, items = list_titles(db, sort="category", direction="asc")
    assert [i["category"] for i in items[:3]] == ["sports", "technology", "technology"]
    total, items = list_titles(db, category="technology")
    assert total == 2 and {i["category"] for i in items} == {"technology"}
    assert title_categories(db)[0] == {"category": "technology", "articles": 2}


def test_offset_paging_is_stable(db):
    seed(db)
    seed_empty_cat(db)
    seen = []
    for off in (0, 2, 4):
        _, items = list_titles(db, sort="category", direction="asc", limit=2, offset=off)
        seen += [i["id"] for i in items]
    assert len(seen) == 5 and len(set(seen)) == 5
    with client() as c:
        r = c.get("/api/v2/news/titles/categories")
        assert r.status_code == 200 and r.json()["data"][0]["category"] == "technology"
        r = c.get("/api/v2/news/titles?category=sports")
        assert r.json()["data"]["total"] == 1
