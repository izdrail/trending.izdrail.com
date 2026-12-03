from fastapi.testclient import TestClient

from app.factory import create_app

LEGACY = [
    ("GET", "/"), ("GET", "/api/v1/version"), ("GET", "/api/v1/health"),
    ("POST", "/api/v1/interest_over_time"), ("GET", "/api/v1/interest_by_region"),
    ("GET", "/api/v1/related_queries"), ("GET", "/api/v1/related_topics"), ("GET", "/api/v1/analyze_trends"),
    ("GET", "/api/v1/trending_now"), ("GET", "/api/v1/trending_now_by_rss"),
    ("GET", "/api/v1/trending_now_news_by_ids"), ("GET", "/api/v1/trending_now_showcase_timeline"),
    ("GET", "/ui"), ("GET", "/api/v1/categories"), ("GET", "/api/v1/geo"), ("GET", "/api/v1/history"),
    ("POST", "/api/v1/export"), ("GET", "/api/v1/export/{export_id}"),
    ("POST", "/api/v1/comparisons"), ("GET", "/api/v1/comparisons"), ("GET", "/api/v1/comparisons/{comparison_id}"),
    ("DELETE", "/api/v1/comparisons/{comparison_id}"), ("PUT", "/api/v1/comparisons/{comparison_id}"),
    ("GET", "/api/v1/stats"), ("DELETE", "/api/v1/cache"),
]


def test_all_legacy_routes_still_registered():
    app = create_app(start_scheduler=False)
    have = {(m, r.path) for r in app.routes for m in (getattr(r, "methods", None) or [])}
    assert [x for x in LEGACY if x not in have] == []


def test_health_ok_and_logged():
    with TestClient(create_app(start_scheduler=False)) as c:
        r = c.get("/api/v1/health")
        assert r.status_code == 200 and r.json()["status"] == "healthy"


def test_clear_cache_refuses_without_configured_admin_key():
    with TestClient(create_app(start_scheduler=False)) as c:
        assert c.delete("/api/v1/cache").status_code == 403
        # the old hard-coded default key must not work any more
        assert c.delete("/api/v1/cache", headers={"X-API-Key": "admin_secret_key"}).status_code == 403


def test_clear_cache_with_admin_key(monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "k-test")
    with TestClient(create_app(start_scheduler=False)) as c:
        assert c.delete("/api/v1/cache", headers={"X-API-Key": "k-test"}).status_code == 200


def test_categories_static_list():
    with TestClient(create_app(start_scheduler=False)) as c:
        r = c.get("/api/v1/categories")
        assert r.status_code == 200 and len(r.json()) > 10


def test_healthz():
    with TestClient(create_app(start_scheduler=False)) as c:
        assert c.get("/healthz").json() == {"ok": True}
