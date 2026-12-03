"""/api/v2 read endpoints owned by lane A. Controllers: parse, call services, wrap in the envelope. No external calls."""
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.core.categories import CATEGORIES
from app.db.session import get_db
from app.services import trends_query as tq

router = APIRouter(prefix="/api/v2", tags=["v2"])

RANGE_Q = Query("7d", pattern="^(24h|7d|30d|90d|12m)$")
GEO_Q = Query(None, min_length=2, max_length=2, description="ISO-3166 alpha-2; omit or WW for all")


def envelope(db: Session, data, **meta):
    return {"data": data, "meta": {**{k: v for k, v in meta.items()},
                                   "generated_at": datetime.utcnow().isoformat() + "Z",
                                   "sources": tq.source_meta(db)}}


def _check_category(category: Optional[str]) -> None:
    if category and category not in CATEGORIES:
        raise HTTPException(status_code=422, detail=f"unknown category; one of {sorted(CATEGORIES)}")


@router.get("/categories")
def categories(db: Session = Depends(get_db)):
    return envelope(db, [{"slug": s, "name": n} for s, n in CATEGORIES.items()])


@router.get("/geos")
def geos(db: Session = Depends(get_db)):
    from sqlalchemy import distinct
    from app.db.models import Snapshot
    rows = sorted(g for (g,) in db.query(distinct(Snapshot.geo)) if g)
    return envelope(db, [{"code": "WW", "name": "Worldwide"}] + [{"code": g} for g in rows])


def _ranked(kind: str, db, range, geo, category, limit):
    _check_category(category)
    items = tq.ranked_topics(db, range, geo, category, kind, limit)
    return envelope(db, items, range=range, geo=geo or "WW", category=category)


@router.get("/trending")
def trending(range: str = RANGE_Q, geo: Optional[str] = GEO_Q, category: Optional[str] = None,
             limit: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)):
    return _ranked("trending", db, range, geo, category, limit)


@router.get("/rising")
def rising(range: str = RANGE_Q, geo: Optional[str] = GEO_Q, category: Optional[str] = None,
           limit: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)):
    return _ranked("rising", db, range, geo, category, limit)


@router.get("/declining")
def declining(range: str = RANGE_Q, geo: Optional[str] = GEO_Q, category: Optional[str] = None,
              limit: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)):
    return _ranked("declining", db, range, geo, category, limit)


@router.get("/keyword/{kw}/history")
def keyword_history(kw: str, range: str = Query("30d", pattern="^(24h|7d|30d|90d|12m)$"),
                    geo: Optional[str] = GEO_Q, db: Session = Depends(get_db)):
    h = tq.keyword_history(db, kw, range, geo)
    if h is None:
        return envelope(db, {"topic": kw, "series": []}, range=range, geo=geo or "WW", known=False)
    return envelope(db, h, range=range, geo=geo or "WW", known=True)


@router.get("/keyword/{kw}")
def keyword(kw: str, range: str = Query("30d", pattern="^(24h|7d|30d|90d|12m)$"),
            geo: Optional[str] = GEO_Q, db: Session = Depends(get_db)):
    """Aggregates what lane A knows (history, rank, growth). Lanes B/C/E add news, questions, social, AI via their own endpoints."""
    h = tq.keyword_history(db, kw, range, geo)
    if h is None:
        return envelope(db, {"topic": kw, "known": False}, range=range, geo=geo or "WW")
    ranked = [i for i in tq.ranked_topics(db, range, geo, None, "trending", 100) if i["slug"] == h["slug"]]
    return envelope(db, {**h, "known": True, "summary": ranked[0] if ranked else None}, range=range, geo=geo or "WW")


@router.get("/compare")
def compare(keywords: str = Query(..., description="comma separated, 2-5"),
            range: str = Query("30d", pattern="^(24h|7d|30d|90d|12m)$"),
            geo: Optional[str] = GEO_Q, db: Session = Depends(get_db)):
    kws: List[str] = [k.strip() for k in keywords.split(",") if k.strip()]
    if not 2 <= len(kws) <= 5:
        raise HTTPException(status_code=422, detail="provide 2-5 keywords")
    return envelope(db, tq.compare(db, kws, range, geo), range=range, geo=geo or "WW")
