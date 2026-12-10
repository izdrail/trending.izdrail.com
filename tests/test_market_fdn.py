"""fdnpy enrichment (financialdata.net): gated by key and tier, context only, never touches orders."""
from datetime import date, timedelta
import pathlib
import re

import httpx
import pytest
from fastapi.testclient import TestClient

from app.factory import create_app
from app.market import fdn

TODAY = date.today()


def _fake(seen, tier_rows=None):
    def send(url, params):
        seen.append((url, dict(params)))
        r = lambda j, c=200: httpx.Response(c, json=j, request=httpx.Request("GET", url))
        if url.endswith("key-metrics"):
            return r([{"trading_symbol": "UEC", "registrant_name": "URANIUM ENERGY", "fiscal_year": "2023", "period_end_date": "2023-07-31", "price_to_earnings_ratio": 9},
                      {"trading_symbol": "UEC", "registrant_name": "URANIUM ENERGY", "fiscal_year": "2024", "period_end_date": "2024-07-31", "price_to_earnings_ratio": 38.51234567, "earnings_per_share": 0.5}])
        if url.endswith("company-information"):
            return r([{"industry": "Energy", "exchange": "NYSE American", "market_cap": 3e9, "number_of_employees": 100}])
        if url.endswith("earnings-calendar"):
            return r([{"trading_symbol": "UEC", "registrant_name": "URANIUM ENERGY", "report_date": params["date"], "earnings_per_share_forecast": 0.1},
                      {"trading_symbol": "ZZZ", "report_date": params["date"]}])
        if url.endswith("insider-transactions"):
            d = (TODAY - timedelta(days=5)).isoformat()
            old = (TODAY - timedelta(days=200)).isoformat()
            return r([{"transaction_date": d, "transaction_code": "P", "amount_of_securities": 100, "price_per_security": 10, "insider_name": "A"},
                      {"transaction_date": d, "transaction_code": "S", "amount_of_securities": 30, "price_per_security": 10, "insider_name": "B"},
                      {"transaction_date": d, "transaction_code": "A", "amount_of_securities": 999, "price_per_security": 1},
                      {"transaction_date": old, "transaction_code": "S", "amount_of_securities": 9999, "price_per_security": 10}])
        if url.endswith("institutional-holdings"):
            return r([{"investor_name": "SMALL", "market_value": 1}, {"investor_name": "BIG", "market_value": 5}])
        return r([], 404)
    return send


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    fdn._cache.clear()
    monkeypatch.delenv("FDN_API_KEY", raising=False)
    monkeypatch.delenv("FDN_TIER", raising=False)


def client():
    return TestClient(create_app(start_scheduler=False))


def test_no_key_is_a_calm_unavailable_state(monkeypatch):
    seen = []
    monkeypatch.setattr(fdn, "_send", _fake(seen))
    with client() as c:
        assert c.get("/api/v2/market/status").json()["configured"] is False
        j = c.get("/api/v2/market/fundamentals?symbol=UEC").json()
        assert j == {"available": False, "reason": "no_key", "message": "fdnpy key not configured"}
        assert c.get("/api/v2/market/radar?symbols=UEC").json()["reason"] == "no_key"
    assert seen == []


def test_standard_gets_fundamentals_and_premium_features_do_not_call_the_api(monkeypatch):
    monkeypatch.setenv("FDN_API_KEY", "K-SECRET-1")
    seen = []
    monkeypatch.setattr(fdn, "_send", _fake(seen))
    with client() as c:
        st = c.get("/api/v2/market/status").json()
        assert st["tier"] == "standard" and st["features"] == {"fundamentals": True, "earnings": False, "insider": False, "institutional": False}
        f = c.get("/api/v2/market/fundamentals?symbol=uec").json()
        assert f["available"] and f["symbol"] == "UEC" and f["periodEnd"] == "2024-07-31"
        assert f["metrics"]["price_to_earnings_ratio"] == 38.5123 and f["industry"] == "Energy" and f["context_only"] is True
        n = len(seen)
        for p in ("earnings?symbols=UEC", "radar?symbols=UEC", "activity?symbol=UEC"):
            assert c.get(f"/api/v2/market/{p}").json()["reason"] == "premium_required"
        assert len(seen) == n
        assert c.get("/api/v2/market/fundamentals?symbol=bad%20sym").status_code == 400
    assert all(p["key"] == "K-SECRET-1" for _, p in seen)


def test_premium_earnings_strip_radar_and_activity(monkeypatch):
    monkeypatch.setenv("FDN_API_KEY", "K")
    monkeypatch.setenv("FDN_TIER", "premium")
    seen = []
    monkeypatch.setattr(fdn, "_send", _fake(seen))
    with client() as c:
        e = c.get("/api/v2/market/earnings?symbols=UEC,AAPL&days=7").json()
        assert [i["symbol"] for i in e["items"]] == ["UEC"] * len(e["items"]) and e["items"]  # watchlist filter, ZZZ dropped
        assert all(date.fromisoformat(i["reportDate"]).weekday() < 5 for i in e["items"])
        rd = c.get("/api/v2/market/radar?symbols=UEC").json()["items"][0]
        assert rd["buyValue"] == 1000 and rd["sellValue"] == 300 and rd["netValue"] == 700 and rd["bias"] == "buying"  # grants + stale ignored
        a = c.get("/api/v2/market/activity?symbol=UEC").json()
        assert a["institutional"][0]["investor"] == "BIG" and len(a["recent"]) == 2


def test_errors_never_contain_the_key(monkeypatch):
    monkeypatch.setenv("FDN_API_KEY", "K-SECRET-2")
    monkeypatch.setattr(fdn, "_send", lambda url, params: httpx.Response(403, text="K-SECRET-2", request=httpx.Request("GET", url)))
    with client() as c:
        r = c.get("/api/v2/market/fundamentals?symbol=UEC")
        assert r.status_code == 502 and "K-SECRET-2" not in r.text

    def boom(url, params):
        raise httpx.ConnectError("failed " + url + "?key=K-SECRET-2")
    monkeypatch.setattr(fdn, "_send", boom)
    fdn._cache.clear()
    with client() as c:
        r = c.get("/api/v2/market/fundamentals?symbol=UEC")
        assert r.status_code == 502 and "K-SECRET-2" not in r.text
    from app.core.redact import redact
    assert "K-SECRET-2" not in redact("x K-SECRET-2 y")


def test_results_are_cached(monkeypatch):
    monkeypatch.setenv("FDN_API_KEY", "K")
    seen = []
    monkeypatch.setattr(fdn, "_send", _fake(seen))
    fdn.fundamentals("UEC"); fdn.fundamentals("UEC")
    assert len(seen) == 2  # key-metrics + company-information, once


def test_market_is_read_only_and_never_reaches_orders():
    app = create_app(start_scheduler=False)
    methods = {m for r in app.routes if getattr(r, "path", "").startswith("/api/v2/market") for m in (getattr(r, "methods", None) or [])}
    assert methods <= {"GET", "HEAD"}
    root = pathlib.Path(__file__).resolve().parents[1] / "app"
    for f in list((root / "trading").glob("*.py")) + [root / "api/routers/trading.py", root / "ai/ask.py"]:
        assert not re.search(r"\b(app\.market|from app import market|import fdn)\b", f.read_text()), f"{f.name} must not use fdnpy"
