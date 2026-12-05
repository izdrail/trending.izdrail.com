"""Watchlist: saved keywords that get spike alerts (#83). In-app only; nothing is sent outbound.

Spike detection reuses the existing derived analytics: the 30d ranked view already computes a z-score per topic
from its normalised snapshot series; a watchlisted topic with an anomalous z-score raises one alert per day.
Watchlisted keywords also feed the tracked-keyword set so keyword providers keep them fresh."""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.logging import logger
from app.db.models import Alert, WatchlistKeyword
from app.services import trends_query as tq
from app.services.topics import slugify


def add_keyword(db: Session, keyword: str) -> Optional[WatchlistKeyword]:
    kw = (keyword or "").strip()
    if not kw or len(kw) > 80:
        return None
    existing = (db.query(WatchlistKeyword)
                .filter(func.lower(WatchlistKeyword.keyword) == kw.lower()).first())
    if existing:
        return existing
    row = WatchlistKeyword(keyword=kw, slug=slugify(kw))
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def remove_keyword(db: Session, keyword: str) -> bool:
    kw = (keyword or "").strip().lower()
    n = (db.query(WatchlistKeyword).filter(func.lower(WatchlistKeyword.keyword) == kw)
         .delete(synchronize_session=False))
    db.commit()
    return n > 0


def list_keywords(db: Session) -> List[WatchlistKeyword]:
    return db.query(WatchlistKeyword).order_by(WatchlistKeyword.created_at).all()


def list_alerts(db: Session, limit: int = 50, unread_only: bool = False) -> List[Alert]:
    q = db.query(Alert).order_by(Alert.detected_at.desc())
    if unread_only:
        q = q.filter(Alert.read == 0)
    return q.limit(limit).all()


def unread_count(db: Session) -> int:
    return db.query(Alert).filter(Alert.read == 0).count()


def mark_read(db: Session, ids: Optional[List[int]] = None) -> int:
    q = db.query(Alert).filter(Alert.read == 0)
    if ids:
        q = q.filter(Alert.id.in_(ids))
    n = q.update({"read": 1}, synchronize_session=False)
    db.commit()
    return n


def detect_spikes(db: Session, now: Optional[datetime] = None) -> List[Alert]:
    """One alert per watchlisted topic per day when its 30d z-score is anomalous."""
    now = now or datetime.utcnow()
    kws = list_keywords(db)
    if not kws:
        return []
    slugs = {k.slug: k for k in kws}
    try:
        ranked = tq.ranked_topics(db, "30d", None, None, "trending", 300)
    except Exception:
        logger.exception("watchlist spike scan failed")
        return []
    new: List[Alert] = []
    for item in ranked:
        wl = slugs.get(item["slug"])
        if not wl or not item.get("anomaly"):
            continue
        key = f"spike:{wl.slug}:{now:%Y-%m-%d}"
        if db.query(Alert).filter(Alert.dedupe_key == key).first():
            continue
        z, g = item.get("zscore"), item.get("growth_pct")
        parts = [f"{wl.keyword} is spiking"]
        if z is not None:
            parts.append(f"z-score {z} against its 30-day baseline")
        if g is not None:
            parts.append(f"growth {g:+}% over the period")
        a = Alert(dedupe_key=key, kind="spike", keyword=wl.keyword, slug=wl.slug,
                  message="; ".join(parts), zscore=z, growth_pct=g, detected_at=now)
        db.add(a)
        new.append(a)
    if new:
        db.commit()
        for a in new:
            db.refresh(a)
        logger.info("watchlist: %s new spike alert(s)", len(new))
    return new
