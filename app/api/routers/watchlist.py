"""Watchlist, spike alerts and the daily digest (#83). In-app only; nothing outbound."""
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.services import digest as digest_mod
from app.services import watchlist as wl

router = APIRouter(prefix="/api/v2", tags=["watchlist"])


def _env(data, db: Session, **meta):
    from app.services.trends_query import source_meta
    try:
        sources = source_meta(db)
    except Exception:
        sources = []
    return {"data": data, "meta": {"generated_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                                   "sources": sources, **meta}}


def _kw(row):
    return {"keyword": row.keyword, "slug": row.slug, "created_at": row.created_at.isoformat() + "Z"}


def _alert(a):
    return {"id": a.id, "kind": a.kind, "keyword": a.keyword, "slug": a.slug, "message": a.message,
            "zscore": a.zscore, "growth_pct": a.growth_pct, "read": bool(a.read),
            "detected_at": a.detected_at.isoformat() + "Z"}


class WatchIn(BaseModel):
    keyword: str = Field(min_length=1, max_length=80)


class ReadIn(BaseModel):
    ids: Optional[List[int]] = None


@router.get("/watchlist")
def get_watchlist(db: Session = Depends(get_db)):
    return _env([_kw(k) for k in wl.list_keywords(db)], db)


@router.post("/watchlist")
def add_watch(body: WatchIn, db: Session = Depends(get_db)):
    row = wl.add_keyword(db, body.keyword)
    if row is None:
        raise HTTPException(422, "keyword is empty or too long")
    return _env(_kw(row), db)


@router.delete("/watchlist/{keyword}")
def remove_watch(keyword: str, db: Session = Depends(get_db)):
    if not wl.remove_keyword(db, keyword):
        raise HTTPException(404, "not on the watchlist")
    return _env({"removed": keyword}, db)


@router.get("/alerts")
def get_alerts(unread: bool = False, limit: int = Query(50, ge=1, le=200), db: Session = Depends(get_db)):
    items = [_alert(a) for a in wl.list_alerts(db, limit, unread)]
    return _env({"items": items, "unread": wl.unread_count(db)}, db)


@router.post("/alerts/read")
def mark_alerts_read(body: ReadIn, db: Session = Depends(get_db)):
    return _env({"marked": wl.mark_read(db, body.ids)}, db)


@router.get("/digest")
def get_digest(format: str = Query("json", pattern="^(json|markdown|rss)$"), db: Session = Depends(get_db)):
    d = digest_mod.build_digest(db)
    if format == "markdown":
        return Response(digest_mod.render_markdown(d), media_type="text/markdown; charset=utf-8")
    if format == "rss":
        return Response(digest_mod.render_rss(d), media_type="application/rss+xml; charset=utf-8")
    return _env(d, db)
