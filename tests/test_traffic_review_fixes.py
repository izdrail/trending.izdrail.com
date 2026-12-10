"""Reviewer fixes Dec 10: provider mappings in the websites list, sparse-previous delta label."""
import pytest
from fastapi.testclient import TestClient

from app.factory import create_app
from app.traffic.services.metrics import sparse_previous, _kpi


@pytest.fixture()
def client():
    return TestClient(create_app(start_scheduler=False))


def test_websites_list_includes_provider_mappings(client):
    r = client.post("/api/v2/traffic/websites", json={"domain": "map-me-example.com"})
    assert r.status_code == 201, r.text
    wid = r.json()["id"]
    # unmapped website: mappings is null (column shows an em dash), never crashes
    r = client.get("/api/v2/traffic/websites")
    row = next(w for w in r.json() if w["id"] == wid)
    assert row["mappings"] is None
    # add two mappings; the list joins them as "provider: external_id" ordered by provider
    r = client.put(f"/api/v2/traffic/websites/{wid}/mapping", json={"gsc": "sc-domain:map-me-example.com", "ga4": "properties/123"})
    assert r.status_code == 200, r.text
    r = client.get("/api/v2/traffic/websites")
    row = next(w for w in r.json() if w["id"] == wid)
    assert row["mappings"] == "ga4: properties/123 | gsc: sc-domain:map-me-example.com"


def test_sparse_previous_flags_near_empty_baselines():
    # the reviewer cases: giant deltas off a handful of previous-period events
    assert sparse_previous(633, 8) is True       # +7812% vs 8
    assert sparse_previous(6286, 20) is True     # +31330% vs 20
    assert sparse_previous(780, 11) is True
    assert sparse_previous(3461, 26) is True
    # honest comparisons stay unflagged
    assert sparse_previous(633, 400) is False
    assert sparse_previous(120, 100) is False
    # ratios and averages never reach the count gate
    assert sparse_previous(0.0056, 0.0034) is False
    assert sparse_previous(28.9, 29.2) is False
    # edge cases
    assert sparse_previous(633, 0) is False      # prev==0 already shows "no comparison data"
    assert sparse_previous(None, 8) is False
    assert sparse_previous(8, 633) is False      # drops are not sparse baselines


def test_kpi_payload_carries_sparse_flag():
    k = _kpi(633, 8, "gsc", "2026-12-08")
    assert k["sparsePrevious"] is True and k["pctChange"] is not None
    k = _kpi(633, 400, "gsc", "2026-12-08")
    assert k["sparsePrevious"] is False


def test_unmapped_provider_job_is_skipped_not_failed(db):
    """A website with no mapping for a provider must not turn Integrations/alerts red."""
    from app.traffic import models as m
    from app.traffic import sync as engine

    w = m.TrWebsite(domain="nomap-example.com", display_name="nomap-example.com", active=1, sync_enabled=1)
    db.add(w)
    db.commit()
    for provider in ("gsc", "ga4", "bing", "yandex", "cloudflare"):
        job_id = engine.enqueue_sync(db, provider, w.id, "2026-12-01", "2026-12-01")
        job = db.query(m.TrSyncJob).get(job_id)
        engine.run_job(db, {}, job)
        db.refresh(job)
        assert job.status == "skipped", (provider, job.status, job.error)
        assert job.error and "mapped" in job.error
    conn = db.query(m.TrProviderConnection).all()
    assert all(c.status != "error" for c in conn), [ (c.provider, c.status) for c in conn ]


def _yx_client(handler):
    import httpx
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_yandex_unloaded_host_404_is_empty_not_error(monkeypatch, caplog):
    """A registered host Yandex has not loaded yet answers 404 HOST_NOT_LOADED:
    that is 'no data' (empty result), never a failed sync job. Verified live against
    the Ya.Webmaster API on 2026-12-10 (38/38 mapped host_ids on the account, all 404)."""
    import httpx
    import pytest
    from app.traffic.providers import yandex as yandex_mod
    from app.traffic.providers.base import ProviderError

    monkeypatch.setenv("YANDEX_WEBMASTER_TOKEN", "t")
    monkeypatch.setenv("YANDEX_WEBMASTER_USER_ID", "1")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"host_id": None, "error_code": "HOST_NOT_LOADED",
                                         "error_message": "Host not loaded in Ya.Webmaster yet"})

    p = yandex_mod.YandexWebmasterProvider(client=_yx_client(handler))
    import logging
    with caplog.at_level(logging.WARNING, logger="traffic.yandex"):
        assert p.daily_metrics("https:example.com:443", "2026-12-02", "2026-12-08") == []
    assert p.query_stats("https:example.com:443", "2026-12-02", "2026-12-08") == []
    assert p.summary("https:example.com:443") is None
    # one warning for the host this run, carrying the Yandex error code, no token text
    warns = [r for r in caplog.records if r.name == "traffic.yandex" and r.levelname == "WARNING"]
    assert len(warns) == 1 and "HOST_NOT_LOADED" in warns[0].getMessage()
    assert "ya29" not in warns[0].getMessage() and "OAuth" not in warns[0].getMessage()

    def handler500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error_message": "boom"})

    p = yandex_mod.YandexWebmasterProvider(client=_yx_client(handler500))
    with pytest.raises(ProviderError) as ei:
        p.daily_metrics("https:example.com:443", "2026-12-02", "2026-12-08")
    assert ei.value.retryable  # 5xx stays an error
    with pytest.raises(ProviderError):
        p.query_stats("https:example.com:443", "2026-12-02", "2026-12-08")

    def handler401(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error_message": "bad token"})

    p = yandex_mod.YandexWebmasterProvider(client=_yx_client(handler401))
    with pytest.raises(ProviderError) as ei:
        p.daily_metrics("https:example.com:443", "2026-12-02", "2026-12-08")
    assert not ei.value.retryable and ei.value.status == 401


def test_integrations_status_exposes_yandex_no_data_state(db):
    """Integrations payload carries mappedCounts + yandexRows so the UI can say
    'N hosts mapped, no data loaded yet by Yandex' instead of reading 0 as zero traffic."""
    from app.traffic import models as m
    from app.traffic.router import integrations_status

    w = m.TrWebsite(domain="yx-note-example.com", display_name="yx-note-example.com", active=1, sync_enabled=1)
    db.add(w)
    db.commit()
    db.add(m.TrWebsiteProviderMapping(website_id=w.id, provider="yandex", external_id="https:yx-note-example.com:443"))
    db.commit()
    payload = integrations_status(db)
    assert payload["mappedCounts"]["yandex"] == 1
    assert payload["yandexRows"] == 0
    db.add(m.TrYandexDaily(website_id=w.id, date="2026-12-01", source="yandex", clicks=1, impressions=10, position=None))
    db.commit()
    assert integrations_status(db)["yandexRows"] == 1
