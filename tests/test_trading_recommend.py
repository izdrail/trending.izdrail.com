"""Trading recommendation + paper-order button: deterministic pick, paper-only POST, hard caps."""
import httpx
import pytest
from fastapi.testclient import TestClient

from app.factory import create_app
from app.trading import alpaca, guards, recommend, social

PAPER_ENV = {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"}

ROWS = [
    {"ticker": "AAA", "name": "Alpha", "mentions": 40, "mentions24hAgo": 10, "upvotes": 5, "source": "r/wsb"},
    {"ticker": "BBB", "name": "Beta", "mentions": 30, "mentions24hAgo": 12, "upvotes": 2, "source": "r/stocks"},
    {"ticker": "CCC", "name": "Gamma", "mentions": 5, "mentions24hAgo": 1, "upvotes": 0, "source": "r/wsb"},
]


@pytest.fixture(autouse=True)
def _clear_alpaca_cache():
    alpaca._cache.clear()
    alpaca.reset_submit_guard_for_tests()


def _client(monkeypatch):
    for k, v in PAPER_ENV.items():
        monkeypatch.setenv(k, v)
    return TestClient(create_app(start_scheduler=False))


def _bars_response(close: float):
    def fake_get(url, params, headers):
        if url.startswith(guards.PAPER_TRADING_URL):  # the tradability asset check
            return httpx.Response(200, json={"symbol": url.rsplit("/", 1)[-1], "tradable": True, "class": "us_equity"},
                                  request=httpx.Request("GET", url))
        assert url.startswith(guards.DATA_URL)  # bars always come from the data host, never a trading host
        return httpx.Response(200, json={"bars": [{"t": "2026-12-08T00:00:00Z", "o": close, "h": close, "l": close, "c": close, "v": 1}]},
                              request=httpx.Request("GET", url))
    return fake_get


def _accepted_post(captured: dict):
    real_post = httpx.Client.post

    def fake_post(self, url, **kw):
        if str(url).startswith(guards.PAPER_TRADING_URL):
            captured["url"] = str(url)
            captured["json"] = kw.get("json")
            return httpx.Response(200, json={"id": "o1", "status": "accepted", "symbol": captured["json"]["symbol"],
                                             "qty": captured["json"]["qty"], "side": "buy", "type": "market",
                                             "submitted_at": "2026-12-09T12:00:00Z"},
                                  request=httpx.Request("POST", str(url)))
        return real_post(self, url, **kw)  # the TestClient's own POSTs pass through
    return fake_post


# ---- recommendation -----------------------------------------------------------------------------------------
def test_recommend_picks_top_attention_signal():
    rec = recommend.recommend(ROWS)
    assert rec["symbol"] == "AAA"  # ratio 4.0 beats BBB 2.5; CCC is below MIN_MENTIONS
    assert rec["side"] == "buy" and rec["suggestedQty"] == 1
    assert rec["strength"] == "strong" and rec["attentionRatio"] == 4.0
    assert rec["runnerUps"] == ["BBB"]
    assert "paper" in rec["disclaimer"].lower()


def test_recommend_skips_untradable_signals():
    # AAA has the strongest signal but Alpaca cannot trade it; BBB must win (the PWC 502 bug).
    rec = recommend.recommend(ROWS, is_tradable=lambda s: {"AAA": False, "BBB": True}.get(s))
    assert rec["symbol"] == "BBB"
    assert rec["runnerUps"] == ["AAA"]


def test_recommend_none_when_everything_untradable():
    assert recommend.recommend(ROWS, is_tradable=lambda s: False) is None


def test_recommend_falls_back_when_tradability_unknown():
    assert recommend.recommend(ROWS, is_tradable=lambda s: None)["symbol"] == "AAA"
    assert recommend.recommend(ROWS, is_tradable=lambda s: {"AAA": None, "BBB": True}.get(s))["symbol"] == "BBB"


def test_paper_order_rejects_untradable_asset(monkeypatch):
    monkeypatch.setattr(alpaca, "tradable", lambda s: False)
    monkeypatch.setattr(alpaca, "_send", _bars_response(10.0))
    monkeypatch.setattr(httpx.Client, "post", _accepted_post({}))
    with _client(monkeypatch) as c:
        r = c.post("/api/v2/trading/paper-order", json={"symbol": "PWC", "qty": 1})
        assert r.status_code == 400
        assert "not tradable" in r.json()["detail"]


def test_alpaca_error_carries_alpacas_message():
    from app.trading.alpaca import _error_message
    r = httpx.Response(404, json={"code": 40410000, "message": "asset not found for PWC"},
                       request=httpx.Request("GET", "https://x"))
    assert _error_message(r) == "asset not found for PWC"
    plain = httpx.Response(500, text="oops", request=httpx.Request("GET", "https://x"))
    assert _error_message(plain) == "no detail"


def test_asset_404_returns_none(monkeypatch):
    for k, v in PAPER_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(alpaca, "_send", lambda url, params, headers: httpx.Response(
        404, json={"code": 40410000, "message": "asset not found for PWC"}, request=httpx.Request("GET", url)))
    assert alpaca.asset("PWC") is None
    assert alpaca.tradable("PWC") is False


def test_recommend_none_without_signals():
    assert recommend.recommend([]) is None
    assert recommend.recommend([{"ticker": "AAA", "mentions": 3, "mentions24hAgo": 3, "upvotes": 0, "source": "x"}]) is None


def test_recommendation_endpoint_from_snapshot(db, monkeypatch):
    from app.db.session import SessionLocal
    s = SessionLocal()
    social.save_snapshot(s, ROWS)
    s.close()
    with _client(monkeypatch) as c:
        body = c.get("/api/v2/trading/recommendation").json()
        assert body["recommendation"]["symbol"] == "AAA"
        assert body["reason"] is None


def test_recommendation_endpoint_empty(db, monkeypatch):
    with _client(monkeypatch) as c:
        body = c.get("/api/v2/trading/recommendation").json()
        assert body["recommendation"] is None and body["reason"]


# ---- paper-order button ---------------------------------------------------------------------------------------
def test_paper_order_posts_to_paper_host_only(db, monkeypatch):
    captured = {}
    monkeypatch.setattr(alpaca, "_send", _bars_response(10.0))
    monkeypatch.setattr(httpx.Client, "post", _accepted_post(captured))
    with _client(monkeypatch) as c:
        r = c.post("/api/v2/trading/paper-order", json={"symbol": "AAA", "qty": 2})
        assert r.status_code == 201
        body = r.json()
        assert body["paper"] is True
        assert body["order"]["id"] == "o1" and body["order"]["symbol"] == "AAA"
        assert captured["url"].startswith("https://paper-api.alpaca.markets/")
        assert captured["json"] == {"symbol": "AAA", "qty": "2", "side": "buy",
                                    "type": "market", "time_in_force": "day"}


def test_paper_order_caps_and_validation(monkeypatch):
    monkeypatch.setattr(alpaca, "_send", _bars_response(600.0))
    posted = []
    real_post = httpx.Client.post

    def fake_post(self, url, **kw):
        if str(url).startswith(guards.PAPER_TRADING_URL):
            posted.append(kw.get("json"))
            j = kw["json"]
            return httpx.Response(200, json={"id": "o9", "status": "accepted", "symbol": j["symbol"], "qty": j["qty"],
                                             "side": "buy", "type": "market", "submitted_at": "t"},
                                  request=httpx.Request("POST", str(url)))
        return real_post(self, url, **kw)
    monkeypatch.setattr(httpx.Client, "post", fake_post)
    with _client(monkeypatch) as c:
        assert c.post("/api/v2/trading/paper-order", json={"symbol": "AAA", "qty": 11}).status_code == 400  # qty cap
        assert c.post("/api/v2/trading/paper-order", json={"symbol": "AAA", "qty": 2}).status_code == 400  # $1200 > $1000 cap
        assert c.post("/api/v2/trading/paper-order", json={"symbol": "not a ticker!", "qty": 1}).status_code == 400
        assert c.post("/api/v2/trading/paper-order", json={"symbol": "AAA", "qty": "x"}).status_code == 400
        r = c.post("/api/v2/trading/paper-order", json={"symbol": "AAA", "qty": 1})
        assert r.status_code == 201  # $600 is under the cap
    assert len(posted) == 1  # only the valid order reached the broker


def test_paper_order_requires_keys(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    with TestClient(create_app(start_scheduler=False)) as c:
        assert c.post("/api/v2/trading/paper-order", json={"symbol": "AAA"}).status_code == 503


def test_paper_order_rejects_zero_and_non_integer_qty(monkeypatch):
    monkeypatch.setattr(alpaca, "_send", _bars_response(10.0))
    monkeypatch.setattr(httpx.Client, "post", _accepted_post({}))
    with _client(monkeypatch) as c:
        assert c.post("/api/v2/trading/paper-order", json={"symbol": "AAA", "qty": 0}).status_code == 400
        assert c.post("/api/v2/trading/paper-order", json={"symbol": "AAA", "qty": 1.5}).status_code == 400
        assert c.post("/api/v2/trading/paper-order", json={"symbol": "AAA", "qty": True}).status_code == 400
        assert c.post("/api/v2/trading/paper-order", json={"symbol": "AAA", "qty": "2"}).status_code == 201  # digit string ok


def test_paper_order_double_click_guard_and_client_order_id(monkeypatch):
    captured = {}
    monkeypatch.setattr(alpaca, "_send", _bars_response(10.0))
    monkeypatch.setattr(httpx.Client, "post", _accepted_post(captured))
    with _client(monkeypatch) as c:
        r = c.post("/api/v2/trading/paper-order", json={"symbol": "AAA", "qty": 1, "client_order_id": "uuid-1"})
        assert r.status_code == 201
        assert captured["json"]["client_order_id"] == "uuid-1"  # Alpaca dedupes on this
        again = c.post("/api/v2/trading/paper-order", json={"symbol": "AAA", "qty": 1, "client_order_id": "uuid-2"})
        assert again.status_code == 429  # same symbol inside the double-click window
        other = c.post("/api/v2/trading/paper-order", json={"symbol": "BBB", "qty": 1})
        assert other.status_code == 201  # a different symbol is not blocked
