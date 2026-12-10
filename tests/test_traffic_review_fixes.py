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
