"""Market enrichment (financialdata.net). Context only: nothing here feeds an order, a signal or the AI desk.
Missing key or a feature above the plan answers 200 with available=false and a reason, so the UI can show a calm state."""
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.market import fdn
from app.trading import watchlist

router = APIRouter(prefix="/api/v2/market", tags=["market"])


def _run(fn, *a, **kw):
    try:
        return {"available": True, **fn(*a, **kw)}
    except fdn.NotConfigured:
        return {"available": False, "reason": "no_key", "message": "fdnpy key not configured"}
    except fdn.PremiumRequired as e:
        return {"available": False, "reason": "premium_required", "message": str(e)}
    except ValueError as e:
        raise HTTPException(400, str(e))
    except fdn.FdnError as e:
        raise HTTPException(502, str(e))


def _symbols(raw: str, db: Session):
    if raw.strip():
        return [s for s in raw.split(",") if s.strip()][:50]
    return watchlist.symbols(db)


@router.get("/status")
def status():
    return fdn.status()


@router.get("/fundamentals")
def fundamentals(symbol: str):
    return _run(fdn.fundamentals, symbol)


@router.get("/earnings")
def earnings(symbols: str = "", days: int = Query(7, ge=1, le=14), db: Session = Depends(get_db)):
    return _run(fdn.earnings, _symbols(symbols, db), days)


@router.get("/activity")
def activity(symbol: str):
    return _run(fdn.activity, symbol)


@router.get("/radar")
def radar(symbols: str = "", db: Session = Depends(get_db)):
    return _run(fdn.radar, _symbols(symbols, db))
