"""Forum attention data: ApeWisdom mention snapshots (r/wallstreetbets, 4chan /biz/, r/stocks) stored every 15 minutes."""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import httpx
from sqlalchemy.orm import Session

from app.core.logging import logger
from app.db.models import TradingSocialSnapshot

BASE_URL = "https://apewisdom.io/api/v1.0"
SOURCES = {"wallstreetbets": "r/wsb", "4chan": "/biz/", "stocks": "r/stocks"}
MIN_GAP = timedelta(minutes=5)  # same de-dup as the original: at most one snapshot per 5 minutes
RANGE_DAYS = {"1D": 1, "1W": 7, "1M": 31, "1Y": 366, "5Y": 1830}


def fetch_rows(client: Optional[httpx.Client] = None) -> List[dict]:
    own = client is None
    client = client or httpx.Client(timeout=15)
    rows: List[dict] = []
    try:
        for flt, label in SOURCES.items():
            r = client.get(f"{BASE_URL}/filter/{flt}/", params={"page": 1}, headers={"accept": "application/json"})
            if r.status_code >= 400:
                raise RuntimeError(f"ApeWisdom {r.status_code}")
            for x in r.json().get("results", []):
                rows.append({"ticker": x.get("ticker"), "name": x.get("name"), "rank": x.get("rank"),
                             "mentions": x.get("mentions"), "mentions24hAgo": x.get("mentions_24h_ago"),
                             "rank24hAgo": x.get("rank_24h_ago"), "upvotes": x.get("upvotes"), "source": label})
    finally:
        if own:
            client.close()
    return rows


def save_snapshot(db: Session, rows: List[dict], now: Optional[datetime] = None) -> bool:
    now = now or datetime.utcnow()
    last = db.query(TradingSocialSnapshot).order_by(TradingSocialSnapshot.at.desc()).first()
    if last and now - last.at < MIN_GAP:
        return False
    db.add(TradingSocialSnapshot(at=now, payload=json.dumps(rows)))
    db.commit()
    return True


def history(db: Session, symbol: str, rng: str = "1M") -> dict:
    after = datetime.utcnow() - timedelta(days=RANGE_DAYS.get(rng, 31))
    snaps = (db.query(TradingSocialSnapshot).filter(TradingSocialSnapshot.at >= after)
             .order_by(TradingSocialSnapshot.at.desc()).limit(2000).all())
    out = []
    for s in reversed(snaps):
        rows = [r for r in json.loads(s.payload) if r.get("ticker") == symbol]
        out.append({"at": s.at.isoformat() + "Z", "mentions": sum(int(r.get("mentions") or 0) for r in rows),
                    "upvotes": sum(int(r.get("upvotes") or 0) for r in rows), "sources": rows})
    first = db.query(TradingSocialSnapshot).order_by(TradingSocialSnapshot.at.asc()).first()
    return {"snapshots": out, "earliest": first.at.isoformat() + "Z" if first else None,
            "note": "Recorded from integration onwards. No social history backfill."}


def latest_rows(db: Session) -> List[dict]:
    last = db.query(TradingSocialSnapshot).order_by(TradingSocialSnapshot.at.desc()).first()
    return json.loads(last.payload) if last else []


def collect_once(session_factory) -> bool:
    """One 15-minute tick. Never raises: a failed fetch is logged and the next tick tries again."""
    try:
        rows = fetch_rows()
    except Exception as e:  # noqa: BLE001
        logger.warning("trading social fetch failed: %s", type(e).__name__)
        return False
    if not rows:
        return False
    db = session_factory()
    try:
        return save_snapshot(db, rows)
    finally:
        db.close()
