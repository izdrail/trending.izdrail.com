"""Trading watchlist: the symbols the panel tracks. Display and attention data only, never orders."""
from __future__ import annotations

from typing import List

from sqlalchemy.orm import Session

from app.db.models import TradingWatchlist
from app.trading import alpaca

CAP = 50


class WatchlistError(ValueError):
    pass


def symbols(db: Session) -> List[str]:
    return [r.symbol for r in db.query(TradingWatchlist).order_by(TradingWatchlist.added_at.asc(), TradingWatchlist.symbol.asc()).all()]


def add(db: Session, symbol: str) -> List[str]:
    sym = alpaca.valid_ticker(symbol)  # ValueError("Invalid ticker")
    if db.get(TradingWatchlist, sym) is None:
        if db.query(TradingWatchlist).count() >= CAP:
            raise WatchlistError(f"Watchlist is full ({CAP} symbols)")
        db.add(TradingWatchlist(symbol=sym))
        db.commit()
    return symbols(db)


def remove(db: Session, symbol: str) -> List[str]:
    sym = alpaca.valid_ticker(symbol)
    row = db.get(TradingWatchlist, sym)
    if row is not None:
        db.delete(row)
        db.commit()
    return symbols(db)
