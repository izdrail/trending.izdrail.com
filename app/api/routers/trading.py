"""Trading section (issue #90). Alpaca PAPER account views and social-attention signals. Read-only:
no endpoint places, cancels or closes an order, and the auto-trade loop does not exist in this app."""
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.trading import alpaca, guards, indicators, signals, social

router = APIRouter(prefix="/api/v2/trading", tags=["trading"])


def _now():
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def _alpaca(fn, *a, **kw):
    try:
        return fn(*a, **kw)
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


@router.get("/mentions")
def mentions(limit: int = Query(25, ge=1, le=100), db: Session = Depends(get_db)):
    rows = social.latest_rows(db)
    return {"mentions": signals.aggregate_mentions(rows)[:limit], "generated_at": _now()}


@router.get("/signals")
def get_signals(db: Session = Depends(get_db)):
    agg = signals.aggregate_mentions(social.latest_rows(db))
    return {"signals": signals.scan(agg[:25]), "generated_at": _now(),
            "note": "Attention signals only. Display-only, never creates an order."}


@router.get("/mentions/history")
def mention_history(symbol: str = "SPY", range: str = "1M", db: Session = Depends(get_db)):
    sym = _alpaca(alpaca.valid_ticker, symbol)
    return social.history(db, sym, range)


@router.get("/bars")
def get_bars(symbol: str = "SPY", range: str = "1Y"):
    data = _alpaca(alpaca.bars, symbol, range)
    return {**data, "indicators": indicators.compute(data["bars"])}


@router.get("/news")
def get_news(symbol: str = "SPY", db: Session = Depends(get_db)):
    sym = _alpaca(alpaca.valid_ticker, symbol)
    name = next((m.get("name") or "" for m in signals.aggregate_mentions(social.latest_rows(db)) if m["ticker"] == sym), "")
    return _alpaca(alpaca.news, sym, name)
