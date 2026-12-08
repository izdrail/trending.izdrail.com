"""One-off, idempotent import of the wsb-trader mention history (sqlite table social(at, payload)) into
trading_social_snapshots. The source file is opened read-only and never modified.

    python -m app.trading.import_history /path/to/market.sqlite
"""
from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime
from typing import Tuple

from sqlalchemy.orm import Session

from app.db.models import TradingSocialSnapshot


def _parse(at: str) -> datetime:
    return datetime.fromisoformat(at.replace("Z", "+00:00")).replace(tzinfo=None)


def import_history(db: Session, path: str) -> Tuple[int, int, int]:
    """Returns (source_rows, inserted, skipped). Re-running inserts nothing new."""
    src = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = src.execute("SELECT at, payload FROM social ORDER BY at").fetchall()
    finally:
        src.close()
    have = {r[0] for r in db.query(TradingSocialSnapshot.at).all()}
    inserted = skipped = 0
    for at, payload in rows:
        json.loads(payload)  # refuse corrupt rows rather than copy them
        ts = _parse(at)
        if ts in have:
            skipped += 1
            continue
        db.add(TradingSocialSnapshot(at=ts, payload=payload))
        have.add(ts)
        inserted += 1
    db.commit()
    return len(rows), inserted, skipped


if __name__ == "__main__":  # pragma: no cover
    from app.db.migrations import run_migrations
    from app.db.session import SessionLocal, engine

    run_migrations(engine)
    s = SessionLocal()
    try:
        total, ins, skip = import_history(s, sys.argv[1])
        print(f"source rows={total} inserted={ins} skipped={skip} now_in_db={s.query(TradingSocialSnapshot).count()}")
    finally:
        s.close()
