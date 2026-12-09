"""Step 1 review notes: excluded-domain guard, origin guard, redaction, upsert race."""
import pytest
from fastapi.testclient import TestClient

from app.factory import create_app
from app.traffic import models as m
from app.traffic.upsert import upsert_row


@pytest.fixture()
def client():
    return TestClient(create_app(start_scheduler=False))


def test_excluded_domain_helper():
    assert m.is_excluded_domain("bmwtutorials.com")
    assert m.is_excluded_domain("www.bmwtutorials.com")
    assert m.is_excluded_domain("ourrainwater.com")
    assert not m.is_excluded_domain("izdrail.com")
    assert not m.is_excluded_domain("notbmwtutorials.com")


def test_add_website_rejects_excluded(client):
    r = client.post("/api/v2/traffic/websites", json={"domain": "bmwtutorials.com"})
    assert r.status_code == 400 and "excluded" in r.json()["detail"]
    r = client.post("/api/v2/traffic/websites", json={"domain": "shop.ourrainwater.com"})
    assert r.status_code == 400


def test_origin_guard_blocks_cross_site_mutation(client):
    r = client.post("/api/v2/traffic/websites", json={"domain": "example.com"},
                    headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    # same-origin SPA fetch passes
    r = client.post("/api/v2/traffic/websites", json={"domain": "example.com"},
                    headers={"Origin": "http://testserver"})
    assert r.status_code == 201
    # no Origin header (curl, server-to-server) is not blocked
    r = client.post("/api/v2/traffic/websites", json={"domain": "example.org"})
    assert r.status_code == 201


def test_redact_scrubs_traffic_provider_env(monkeypatch):
    from app.core.redact import redact

    monkeypatch.setenv("GOOGLE_REFRESH_TOKEN", "1//0gRefreshSecretXYZ")
    monkeypatch.setenv("BING_WEBMASTER_API_KEY", "bingkeysecret123")
    assert "1//0gRefreshSecretXYZ" not in redact("failed with 1//0gRefreshSecretXYZ in body")
    assert "bingkeysecret123" not in redact("bingkeysecret123 rejected")
    assert redact("apikey=hunter2hunter2&x=1") == "apikey=[redacted]&x=1"


def test_upsert_recovers_from_unique_race(db, monkeypatch):
    w = m.TrWebsite(domain="race.example", display_name="Race")
    db.add(w)
    db.commit()
    natural = dict(website_id=w.id, date="2026-12-01", source="gsc")
    db.add(m.TrGscDaily(**natural, clicks=1, impressions=1, ctr=0.1, position=1.0))
    db.commit()

    real_query = db.query
    calls = {"n": 0}

    class _StubQ:
        def filter_by(self, **kw):
            return self

        def first(self):
            return None

    def fake_query(model):
        calls["n"] += 1
        return _StubQ() if calls["n"] == 1 else real_query(model)

    monkeypatch.setattr(db, "query", fake_query)
    row = upsert_row(db, m.TrGscDaily, natural,
                     dict(clicks=9, impressions=9, ctr=0.9, position=9.0))
    db.commit()
    assert row.clicks == 9
    assert db.query(m.TrGscDaily).filter_by(**natural).count() == 1
