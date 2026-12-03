from datetime import datetime

from fastapi.testclient import TestClient

from app.db.models import ProviderRun
from app.factory import create_app
from app.providers.base import Capabilities, Provider
from app.providers.dto import CollectionResult


def test_providers_endpoint_reports_status_and_freshness(db, clean_registry):
    class A(Provider):
        name, display_name, default_interval_minutes = "a", "A", 60
        capabilities = Capabilities(news=True)

        async def collect(self, ctx):
            return CollectionResult()

    class B(Provider):
        name, display_name, required_env = "b", "B", ("B_KEY_NOT_SET_XYZ",)
        capabilities = Capabilities(videos=True)

        async def collect(self, ctx):
            return CollectionResult()

    class C(Provider):
        name, display_name, blocker = "c", "C", "paid only"
        capabilities = Capabilities()

        async def collect(self, ctx):
            return CollectionResult()

    for cls in (A, B, C):
        clean_registry.register(cls)
    now = datetime.utcnow()
    db.add(ProviderRun(provider="a", started_at=now, finished_at=now, status="ok", items=3))
    db.commit()
    with TestClient(create_app(start_scheduler=False)) as c:
        data = {p["name"]: p for p in c.get("/api/v1/providers").json()["providers"]}
    assert data["a"]["status"] == "available" and data["a"]["freshness"] == "fresh"
    assert data["b"]["status"] == "unavailable" and data["b"]["freshness"] == "never"
    assert data["c"]["status"] == "blocked" and data["c"]["blocker"] == "paid only"
    assert "B_KEY_NOT_SET_XYZ" in data["b"]["required_env"]


def test_manual_run_requires_admin_key(clean_registry, monkeypatch):
    with TestClient(create_app(start_scheduler=False)) as c:
        assert c.post("/api/v1/providers/a/run").status_code == 403
    monkeypatch.setenv("ADMIN_API_KEY", "k")
    with TestClient(create_app(start_scheduler=False)) as c:
        assert c.post("/api/v1/providers/zzz/run", headers={"x-api-key": "k"}).status_code == 404
