"""Trading section (issue #90). Alpaca PAPER account views and social-attention signals.
The only write to the broker is POST /paper-order: one small manual order per click, always the
paper API, never scheduled. The auto-trade loop does not exist in this app."""
from datetime import datetime

import asyncio

from fastapi import APIRouter, BackgroundTasks, Body, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.ai.client import AIUnavailable
from app.db.session import SessionLocal
from app.trading import alpaca, desk, guards, indicators, recommend, scrape, signals, social, watchlist, chatter

router = APIRouter(prefix="/api/v2/trading", tags=["trading"])


def _now():
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def _alpaca(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except alpaca.DuplicateOrder:
        raise  # the route maps this to 429, not a broker failure
    except alpaca.NotConfigured:
        raise HTTPException(503, "Alpaca paper keys are not configured")
    except ValueError as e:
        raise HTTPException(400, str(e))
    except alpaca.AlpacaError as e:
        raise HTTPException(502, str(e))


@router.get("/status")
def status():
    return {"mode": "paper-only", "autoTradeLoop": guards.AUTO_TRADE_LOOP, "alpacaConfigured": alpaca.configured(),
            "generated_at": _now()}


@router.get("/account")
def account():
    return _alpaca(alpaca.account)


@router.get("/positions")
def positions():
    return _alpaca(alpaca.positions)


@router.get("/orders")
def orders(limit: int = Query(25, ge=1, le=100)):
    return _alpaca(alpaca.orders, limit)


@router.get("/equity")
def equity(range: str = "1M"):
    return _alpaca(alpaca.equity_history, range)


@router.get("/watchlist")
def get_watchlist(db: Session = Depends(get_db)):
    return {"symbols": watchlist.symbols(db), "cap": watchlist.CAP}


@router.post("/watchlist", status_code=201)
def add_watchlist(bg: BackgroundTasks, body: dict = Body(...), db: Session = Depends(get_db)):
    try:
        before = set(watchlist.symbols(db))
        syms = watchlist.add(db, str(body.get("symbol", "")))
        new = [x for x in syms if x not in before]
        for sym in new:  # a newly added symbol gets one scrape right away
            bg.add_task(scrape.scrape_symbol, SessionLocal, sym)
        return {"symbols": syms, "cap": watchlist.CAP}
    except watchlist.WatchlistError as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.delete("/watchlist/{symbol}")
def delete_watchlist(symbol: str, db: Session = Depends(get_db)):
    try:
        return {"symbols": watchlist.remove(db, symbol), "cap": watchlist.CAP}
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/mentions")
def mentions(limit: int = Query(25, ge=1, le=100), db: Session = Depends(get_db)):
    rows = social.latest_rows(db)
    return {"mentions": signals.aggregate_mentions(rows)[:limit], "generated_at": _now()}


@router.get("/signals")
def get_signals(db: Session = Depends(get_db)):
    agg = signals.aggregate_mentions(social.latest_rows(db))
    return {"signals": signals.scan(agg[:25]), "generated_at": _now(),
            "note": "Attention signals only. The paper-trade button places orders only on the paper account."}


@router.get("/recommendation")
def recommendation(db: Session = Depends(get_db)):
    rec = recommend.recommend(social.latest_rows(db), is_tradable=_safe_tradable)
    return {"recommendation": rec, "generated_at": _now(),
            "note": recommend.DISCLAIMER,
            "reason": None if rec else "No tradable attention signal right now - nothing to recommend."}


def _safe_tradable(symbol: str):
    try:
        return alpaca.tradable(symbol)
    except Exception:
        return None  # unknown: never let the check blank the page


@router.post("/paper-order", status_code=201)
def paper_order(body: dict = Body(...)):
    """Place the button's order: one small market BUY on the Alpaca PAPER account. Never live, never automatic."""
    symbol = str(body.get("symbol") or "")
    raw_qty = body.get("qty", 1)
    if isinstance(raw_qty, bool) or not isinstance(raw_qty, int):
        if isinstance(raw_qty, str) and raw_qty.isdigit():
            raw_qty = int(raw_qty)
        else:
            raise HTTPException(400, "qty must be a whole number")
    if raw_qty == 0:
        raise HTTPException(400, "qty must be at least 1")
    client_order_id = body.get("client_order_id")
    if client_order_id is not None and not isinstance(client_order_id, str):
        raise HTTPException(400, "client_order_id must be a string")
    try:
        o = _alpaca(alpaca.submit_paper_order, symbol, raw_qty, client_order_id)
    except alpaca.DuplicateOrder as e:
        raise HTTPException(429, str(e))
    return {"order": {"id": o.get("id"), "status": o.get("status"), "symbol": o.get("symbol"),
                      "qty": o.get("qty"), "side": o.get("side"), "type": o.get("type"),
                      "submittedAt": o.get("submitted_at")},
            "paper": True, "note": "Paper order submitted to the Alpaca paper account. Fake money."}


@router.get("/mentions/history")
def mention_history(symbol: str = "SPY", range: str = "1M", db: Session = Depends(get_db)):
    sym = _alpaca(alpaca.valid_ticker, symbol)
    return social.history(db, sym, range)


@router.get("/bars")
def get_bars(symbol: str = "SPY", range: str = "1Y"):
    data = _alpaca(alpaca.bars, symbol, range)
    return {**data, "indicators": indicators.compute(data["bars"])}


@router.get("/posts")
def get_posts(symbol: str = "SPY", network: str = "", limit: int = Query(30, ge=1, le=100), db: Session = Depends(get_db)):
    try:
        sym = alpaca.valid_ticker(symbol)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if network and network not in scrape.NETWORKS:
        raise HTTPException(400, "Unknown network")
    return chatter.posts(db, sym, network or None, limit)


@router.get("/news")
def get_news(symbol: str = "SPY", db: Session = Depends(get_db)):
    """Alpaca news + Trending news + scraped posts, de-duplicated, every item tagged with its source."""
    sym = _alpaca(alpaca.valid_ticker, symbol)
    name = next((m.get("name") or "" for m in signals.aggregate_mentions(social.latest_rows(db)) if m["ticker"] == sym), "")
    try:
        alp = alpaca.news(sym, name)
    except (alpaca.NotConfigured, alpaca.AlpacaError):
        alp = {"symbol": sym, "provider": "Alpaca news feed", "items": [], "error": "unavailable"}
    return chatter.merged_news(db, sym, name, alp)


def _gather_desk() -> dict:
    """Collect the AI desk's inputs: top mentions, signals, headlines for the top two signals, SPY + signal bars."""
    db = SessionLocal()
    try:
        agg = signals.aggregate_mentions(social.latest_rows(db))
    finally:
        db.close()
    sigs = signals.scan(agg[:25])
    symbols = list(dict.fromkeys(["SPY"] + [s["ticker"] for s in sigs[:2]]))
    headlines, market = [], []
    for sym in symbols:
        try:
            name = next((m.get("name") or "" for m in agg if m["ticker"] == sym), "")
            headlines.append(alpaca.news(sym, name))
        except Exception:  # noqa: BLE001
            headlines.append({"symbol": sym, "error": "News feed unavailable", "items": []})
        try:
            b = alpaca.bars(sym, "1M")["bars"]
            ind = indicators.compute(b)
            if b:
                market.append({"symbol": sym, "lastBar": {"date": b[-1]["t"], "close": b[-1]["c"]},
                               "sma20": ind["sma20"][-1], "rsi14": ind["rsi14"][-1], "dailyClose": [x["c"] for x in b[-15:]]})
        except Exception:  # noqa: BLE001
            pass
    return desk.build_inputs(agg, sigs, headlines, market)


@router.get("/ai")
def ai_status():
    return desk.status()


@router.post("/ai", status_code=202)
async def ai_run():
    """Starts one AI desk analysis (display-only text). This is not an order endpoint."""
    st = desk.status()
    if not st["busy"]:
        async def job():
            try:
                await desk.analyze(_gather_desk)
            except (AIUnavailable, alpaca.AlpacaError, alpaca.NotConfigured):
                pass
        asyncio.create_task(job())
    return {"accepted": True, **desk.status()}
