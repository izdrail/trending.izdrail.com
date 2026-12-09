"""Trading section (#90): paper-only guards, one manual paper-order button, signals, indicators, snapshot storage."""
import json
from datetime import datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from app.factory import create_app
from app.trading import alpaca, guards, indicators, signals, social

PAPER_ENV = {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s"}


# ---- guards -------------------------------------------------------------------------------------------------------
def test_paper_url_only_relative_paths_on_paper_host():
    assert guards.paper_url("account") == "https://paper-api.alpaca.markets/v2/account"
    for bad in ("https://api.alpaca.markets/v2/account", "//api.alpaca.markets/x", "http://x", ""):
        with pytest.raises(guards.LiveTradingForbidden):
            guards.paper_url(bad)


def test_startup_refuses_live_configuration():
    guards.check_environment({})
    guards.check_environment({"ALPACA_BASE_URL": "https://paper-api.alpaca.markets"})
    for env in ({"ALPACA_BASE_URL": "https://api.alpaca.markets"}, {"ALPACA_LIVE": "1"},
                {"APCA_API_BASE_URL": "https://example.com"}):
        with pytest.raises(guards.LiveTradingForbidden):
            guards.check_environment(env)


def test_auto_trade_loop_is_off_and_not_env_controlled(monkeypatch):
    monkeypatch.setenv("AUTO_TRADE_LOOP", "1")
    monkeypatch.setenv("PAPER_LOOP", "1")
    assert guards.AUTO_TRADE_LOOP is False
    with TestClient(create_app(start_scheduler=False)) as c:
        assert c.get("/api/v2/trading/status").json()["autoTradeLoop"] is False


def test_paper_order_is_the_only_broker_write_path():
    # Stefan authorized exactly one manual paper-order button (2026-12-09): one small market BUY per click,
    # PAPER account only. Everything else stays read-only: no cancel, close, sell or scheduled order paths.
    names = " ".join(n.lower() for n in dir(alpaca))
    for word in ("cancel", "close", "execute", "sell"):
        assert word not in names
    assert "submit_paper_order" in dir(alpaca)  # the single allowed write, guarded below
    app = create_app(start_scheduler=False)
    methods = {m for r in app.routes if getattr(r, "path", "").startswith("/api/v2/trading")
               for m in (getattr(r, "methods", None) or [])}
    assert methods <= {"GET", "HEAD", "POST", "DELETE"}
    posts = sorted(r.path for r in app.routes if getattr(r, "path", "").startswith("/api/v2/trading") and "POST" in (getattr(r, "methods", None) or []))
    assert posts == ["/api/v2/trading/ai", "/api/v2/trading/paper-order", "/api/v2/trading/watchlist"]  # AI desk run (text), the one paper-order button, the watchlist
    dels = [r.path for r in app.routes if getattr(r, "path", "").startswith("/api/v2/trading") and "DELETE" in (getattr(r, "methods", None) or [])]
    assert dels == ["/api/v2/trading/watchlist/{symbol}"]
    writes = [r.path.lower() for r in app.routes if getattr(r, "path", "").startswith("/api/v2/trading")
              and (getattr(r, "methods", None) or set()) & {"POST", "DELETE", "PUT", "PATCH"}]
    assert not any(w in p for p in writes for w in ("cancel", "close", "sell", "position"))  # no other broker-write shape
    assert [p for p in writes if any(w in p for w in ("order", "trade", "buy"))] == ["/api/v2/trading/paper-order"]


def test_paper_order_function_uses_paper_url_and_caps():
    import inspect
    from app.trading import alpaca as a
    src = inspect.getsource(a.submit_paper_order)
    assert "paper_post" in src and "guards.paper_url" in inspect.getsource(a.paper_post)
    assert "MAX_PAPER_QTY" in src and "MAX_PAPER_NOTIONAL" in src
    assert guards.AUTO_TRADE_LOOP is False


def test_startup_and_collector_never_post(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("trading must never POST")
    monkeypatch.setattr(httpx.Client, "post", boom)
    monkeypatch.setattr(httpx.AsyncClient, "post", boom)
    monkeypatch.setattr(social, "fetch_rows", lambda client=None, wanted=None: [])
    with TestClient(create_app(start_scheduler=True)):
        pass
    assert social.collect_once(lambda: None) is False


# ---- signals ------------------------------------------------------------------------------------------------------
def test_signal_rule_and_aggregation():
    rows = [{"ticker": "AAA", "name": "A", "mentions": 20, "mentions24hAgo": 10, "upvotes": 5, "source": "r/wsb"},
            {"ticker": "AAA", "name": "A", "mentions": 10, "mentions24hAgo": 4, "upvotes": 1, "source": "/biz/"},
            {"ticker": "BBB", "name": "B", "mentions": 9, "mentions24hAgo": 1, "upvotes": 0, "source": "r/wsb"},
            {"ticker": "CCC", "name": "C", "mentions": 40, "mentions24hAgo": 0, "upvotes": 0, "source": "r/wsb"},
            {"ticker": "DDD", "name": "D", "mentions": 30, "mentions24hAgo": 25, "upvotes": 0, "source": "r/wsb"}]
    agg = signals.aggregate_mentions(rows)
    assert agg[0]["ticker"] == "CCC" and agg[0]["rank"] == 1
    aaa = next(x for x in agg if x["ticker"] == "AAA")
    assert aaa["mentions"] == 30 and aaa["mentions24hAgo"] == 14
    got = {s["ticker"]: s for s in signals.scan(agg)}
    assert set(got) == {"AAA"}  # BBB below the floor, CCC no baseline, DDD ratio 1.2
    assert got["AAA"]["ratio"] == 2.1 and got["AAA"]["strength"] == "moderate"
    assert signals.check_signal({"ticker": "X", "mentions": 50, "mentions24hAgo": 10})["strength"] == "extreme"


# ---- indicators ---------------------------------------------------------------------------------------------------
def test_indicators_shape_and_values():
    bars = [{"c": 100 + i} for i in range(40)]
    ind = indicators.compute(bars)
    assert len(ind["sma20"]) == 40 and ind["sma20"][18] is None and ind["sma20"][19] == pytest.approx(109.5)
    assert ind["rsi14"][13] is None and ind["rsi14"][14] == 100  # monotonic rise, no losses
    assert ind["bollinger"][19]["upper"] > ind["bollinger"][19]["lower"]
    assert len(ind["macd"]) == 40 and len(ind["macdSignal"]) == 40
    assert indicators.compute([])["sma20"] == []


# ---- snapshot storage ---------------------------------------------------------------------------------------------
def test_snapshot_dedupe_and_history(db):
    t0 = datetime(2026, 12, 8, 8, 0, 0)
    rows = [{"ticker": "SPY", "mentions": 7, "upvotes": 3, "source": "r/wsb"},
            {"ticker": "SPY", "mentions": 5, "upvotes": 1, "source": "/biz/"}, {"ticker": "QQQ", "mentions": 2, "upvotes": 0, "source": "r/wsb"}]
    assert social.save_snapshot(db, rows, t0) is True
    assert social.save_snapshot(db, rows, t0 + timedelta(minutes=2)) is False  # inside the 5 minute gap
    assert social.save_snapshot(db, rows, t0 + timedelta(minutes=15)) is True
    h = social.history(db, "SPY", "5Y")
    assert len(h["snapshots"]) == 2 and h["snapshots"][0]["mentions"] == 12 and h["earliest"].startswith("2026-12-08")
    assert len(social.latest_rows(db)) == 3


# ---- API ----------------------------------------------------------------------------------------------------------
def test_api_requires_keys_and_validates_input(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    with TestClient(create_app(start_scheduler=False)) as c:
        assert c.get("/api/v2/trading/account").status_code == 503
        assert c.get("/api/v2/trading/bars?symbol=bad%20sym").status_code == 400
        assert c.get("/api/v2/trading/equity?range=9Y").status_code in (400, 503)


def test_api_account_and_bars_use_paper_and_data_hosts(monkeypatch):
    for k, v in PAPER_ENV.items():
        monkeypatch.setenv(k, v)
    seen = []

    def fake_get(url, params, headers):
        seen.append(url)
        if url.endswith("/account"):
            return httpx.Response(200, json={"equity": "1000", "status": "ACTIVE"}, request=httpx.Request("GET", url))
        if "/bars" in url:
            bars = [{"t": f"2026-12-0{(i % 7) + 1}T00:00:00Z", "c": 10 + i} for i in range(30)]
            return httpx.Response(200, json={"bars": bars}, request=httpx.Request("GET", url))
        return httpx.Response(500, request=httpx.Request("GET", url))
    monkeypatch.setattr(alpaca, "_send", fake_get)
    alpaca._cache.clear()
    with TestClient(create_app(start_scheduler=False)) as c:
        assert c.get("/api/v2/trading/account").json()["status"] == "ACTIVE"
        j = c.get("/api/v2/trading/bars?symbol=spy&range=1M").json()
        assert j["symbol"] == "SPY" and len(j["indicators"]["sma20"]) == 30
        assert c.get("/api/v2/trading/orders").status_code == 502
    assert "https://paper-api.alpaca.markets/v2/account" in seen
    assert all(u.startswith(("https://paper-api.alpaca.markets/", "https://data.alpaca.markets/")) for u in seen)


def test_error_messages_never_contain_keys(monkeypatch):
    for k, v in {"ALPACA_API_KEY": "KEYID-SECRET-1", "ALPACA_SECRET_KEY": "SECRET-VALUE-2"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(alpaca, "_send", lambda url, params, headers: httpx.Response(403, text="KEYID-SECRET-1", request=httpx.Request("GET", url)))
    with TestClient(create_app(start_scheduler=False)) as c:
        body = c.get("/api/v2/trading/account").text
    assert "KEYID-SECRET-1" not in body and "SECRET-VALUE-2" not in body


def test_signals_and_mentions_endpoints_from_snapshot(db):
    from app.db.session import SessionLocal
    s = SessionLocal()
    social.save_snapshot(s, [{"ticker": "AAA", "name": "A", "mentions": 30, "mentions24hAgo": 10, "upvotes": 1, "source": "r/wsb"}])
    s.close()
    with TestClient(create_app(start_scheduler=False)) as c:
        assert c.get("/api/v2/trading/signals").json()["signals"][0]["ticker"] == "AAA"
        assert c.get("/api/v2/trading/mentions").json()["mentions"][0]["rank"] == 1


# ---- history import -----------------------------------------------------------------------------------------------
def test_history_import_is_idempotent_and_read_only(db, tmp_path):
    import sqlite3
    from app.trading.import_history import import_history
    path = tmp_path / "market.sqlite"
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE social(at TEXT PRIMARY KEY, payload TEXT NOT NULL)")
    for i in range(3):
        c.execute("INSERT INTO social VALUES(?,?)", (f"2026-11-29T08:0{i}:02.381Z", json.dumps([{"ticker": "SPY", "mentions": i, "upvotes": 0, "source": "r/wsb"}])))
    c.commit()
    c.close()
    before = path.read_bytes()
    assert import_history(db, str(path)) == (3, 3, 0)
    assert import_history(db, str(path)) == (3, 0, 3)  # re-run adds nothing
    assert path.read_bytes() == before
    h = social.history(db, "SPY", "5Y")
    assert [s["mentions"] for s in h["snapshots"]] == [0, 1, 2] and h["earliest"].startswith("2026-11-29T08:00:02")


# ---- AI desk ------------------------------------------------------------------------------------------------------
class FakeAI:
    def __init__(self, out):
        self.out, self.calls = out, 0

    async def chat_json(self, system, user, **kw):
        self.calls += 1
        assert "No buy/sell or trade signals" in system
        return self.out


def _inputs():
    return {"asOf": "x", "priceFeed": "p", "signals": [], "headlines": [],
            "mentions": [{"ticker": "AAA", "name": "A", "mentions": 30, "previous24h": 10}],
            "market": [{"symbol": "SPY", "lastBar": None}]}


def test_ai_desk_filters_output_and_caches():
    import asyncio
    from app.trading import desk
    desk.reset_for_tests()
    out = {"summary": "Quiet tape. You should buy now.", "limitations": "Daily bars are stale.",
           "ideas": [{"ticker": "AAA", "stance": "BUY", "confidence": "high", "reason": "Attention is elevated. Rising interest is clear.", "risks": "Social bias."},
                     {"ticker": "ZZZ", "stance": "WATCH", "confidence": "low", "reason": "unknown ticker", "risks": ""}]}
    ai = FakeAI(out)
    res = asyncio.run(desk.analyze(_inputs, client=ai))
    assert [i["ticker"] for i in res["ideas"]] == ["AAA"]
    i = res["ideas"][0]
    assert i["stance"] == "WATCH" and i["confidence"] == "low" and "Rising interest" not in i["reason"]
    assert "should buy" not in res["modelNote"].lower()
    assert res["facts"][0]["change"] == 20 and res["facts"][0]["changePct"] == 200
    again = asyncio.run(desk.analyze(_inputs, client=ai))
    assert again["cached"] is True and ai.calls == 1
    desk.reset_for_tests()


def test_ai_desk_rejects_garbage_and_cools_down():
    import asyncio
    from app.ai.client import AIUnavailable
    from app.trading import desk
    desk.reset_for_tests()
    with pytest.raises(AIUnavailable):
        asyncio.run(desk.analyze(_inputs, client=FakeAI({"nope": 1})))
    with pytest.raises(AIUnavailable, match="cooldown"):
        asyncio.run(desk.analyze(_inputs, client=FakeAI({})))
    desk.reset_for_tests()


# ---- watchlist ----------------------------------------------------------------------------------------------------
def test_watchlist_api_add_remove_validate_cap(db):
    from app.trading import watchlist
    assert watchlist.add(db, "uec") == ["UEC"]
    assert watchlist.add(db, "UEC") == ["UEC"]  # idempotent
    assert watchlist.add(db, "spy") == ["UEC", "SPY"]
    for bad in ("bad sym", "", "1ABC", "TOOLONGTICKER1"):
        with pytest.raises(ValueError):
            watchlist.add(db, bad)
    assert watchlist.remove(db, "uec") == ["SPY"]
    assert watchlist.remove(db, "NOPE") == ["SPY"]
    for i in range(watchlist.CAP - 1):
        watchlist.add(db, f"T{i}")
    with pytest.raises(watchlist.WatchlistError):
        watchlist.add(db, "ZZZ")


def test_watchlist_routes(monkeypatch):
    with TestClient(create_app(start_scheduler=False)) as c:
        r = c.post("/api/v2/trading/watchlist", json={"symbol": "uec"})
        assert r.status_code == 201 and "UEC" in r.json()["symbols"]
        assert c.post("/api/v2/trading/watchlist", json={"symbol": "bad sym"}).status_code == 400
        assert "UEC" in c.get("/api/v2/trading/watchlist").json()["symbols"]
        assert "UEC" not in c.delete("/api/v2/trading/watchlist/UEC").json()["symbols"]
        assert c.delete("/api/v2/trading/watchlist/bad%20sym").status_code == 400


def test_migration_5_seeds_spy_once():
    from sqlalchemy import create_engine, text
    from app.db.migrations import _v5_trading_watchlist
    eng = create_engine("sqlite://")
    _v5_trading_watchlist(eng)
    _v5_trading_watchlist(eng)
    with eng.begin() as conn:
        assert [r[0] for r in conn.execute(text("SELECT symbol FROM trading_watchlist"))] == ["SPY"]


# ---- collector pages until the watchlist is found ------------------------------------------------------------------
class _Pager:
    """Fake ApeWisdom: 3 pages per forum, UEC only on page 3, SPY on page 1, NOPE nowhere."""
    def __init__(self):
        self.pages = []

    def get(self, url, params, headers):
        page = params["page"]
        self.pages.append((url.rsplit("/", 2)[-2], page))
        res = {1: [{"ticker": "SPY", "mentions": 9, "upvotes": 1, "rank": 1}], 2: [{"ticker": "AAA", "mentions": 3, "rank": 101}],
               3: [{"ticker": "UEC", "mentions": 4, "upvotes": 2, "rank": 201}]}[page]
        return httpx.Response(200, json={"pages": 3, "results": res}, request=httpx.Request("GET", url))


def test_fetch_rows_pages_until_watchlist_found_and_zero_fills():
    p = _Pager()
    rows = social.fetch_rows(client=p, wanted=["SPY", "UEC", "NOPE"])
    wsb = [r for r in rows if r["source"] == "r/wsb"]
    assert {r["ticker"] for r in wsb} == {"SPY", "AAA", "UEC", "NOPE"}
    assert next(r for r in wsb if r["ticker"] == "UEC")["mentions"] == 4
    nope = next(r for r in wsb if r["ticker"] == "NOPE")
    assert nope["mentions"] == 0 and nope["upvotes"] == 0
    assert ("wallstreetbets", 3) in p.pages


def test_fetch_rows_page_one_only_without_watchlist_and_stops_early():
    p = _Pager()
    social.fetch_rows(client=p, wanted=None)
    assert {pg for _, pg in p.pages} == {1}
    p2 = _Pager()
    social.fetch_rows(client=p2, wanted=["SPY"])
    assert {pg for _, pg in p2.pages} == {1}  # found on page 1, no extra calls


def test_history_shows_zero_row_for_missing_symbol(db):
    rows = social.fetch_rows(client=_Pager(), wanted=["NOPE"])
    assert social.save_snapshot(db, rows, datetime(2026, 12, 8, 9, 0, 0))
    h = social.history(db, "NOPE", "5Y")
    assert h["snapshots"][0]["mentions"] == 0


def test_migration_6_seeds_uec_and_keeps_user_removals_idempotent():
    from sqlalchemy import create_engine, text
    from app.db.migrations import _v5_trading_watchlist, _v6_watchlist_uec
    eng = create_engine("sqlite://")
    _v5_trading_watchlist(eng)
    _v6_watchlist_uec(eng)
    _v6_watchlist_uec(eng)
    with eng.begin() as conn:
        assert sorted(r[0] for r in conn.execute(text("SELECT symbol FROM trading_watchlist"))) == ["SPY", "UEC"]
