"""Community/social read API (lane C). Reads stored rows only; no outbound HTTP."""
from datetime import datetime, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.models import ProviderRun, QuestionRow, SignalRow, VideoRow
from app.db.session import get_db
from app.providers.registry import all_providers, provider_status

router = APIRouter(prefix="/api/v2", tags=["social"])

SOCIAL = ("hackernews", "devto", "stackexchange", "lobsters", "producthunt", "mastodon", "bluesky", "reddit", "youtube")
RANGES = {"24h": 1, "7d": 7, "30d": 30, "90d": 90, "12m": 365}


def _sources(db: Session, names):
    out = []
    by_name = {p.name: p for p in all_providers()}
    for n in names:
        p = by_name.get(n)
        if not p:
            continue
        last = (db.query(func.max(ProviderRun.finished_at))
                .filter(ProviderRun.provider == n, ProviderRun.status == "ok").scalar())
        out.append({"provider": n, "status": provider_status(p).value,
                    "last_ok_at": last.isoformat() + "Z" if last else None,
                    "freshness": "never" if not last else
                    ("fresh" if (datetime.utcnow() - last).total_seconds() / 60 <= p.default_interval_minutes * 1.5 else "stale")})
    return out


def _meta(db, names, **kw):
    return {**kw, "generated_at": datetime.utcnow().isoformat() + "Z", "sources": _sources(db, names)}


@router.get("/social")
def social(platform: Optional[str] = None, geo: Optional[str] = None, range: str = "24h",
           limit: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)):
    names = [platform] if platform else list(SOCIAL)
    since = datetime.utcnow() - timedelta(days=RANGES.get(range, 1))
    items = []
    for n in names:
        latest = db.query(func.max(SignalRow.captured_at)).filter(SignalRow.provider == n, SignalRow.captured_at >= since).scalar()
        if not latest:
            continue
        q = db.query(SignalRow).filter(SignalRow.provider == n, SignalRow.captured_at == latest)
        if geo and geo != "WW":
            q = q.filter(SignalRow.geo == geo)
        for r in q.all():
            ex = r.extra or {}
            items.append({"platform": n, "title": r.keyword, "url": r.source_url, "metric": r.metric_name,
                          "metric_type": r.metric_type, "value": r.value, "captured_at": r.captured_at.isoformat() + "Z",
                          "discussion_url": ex.get("discussion_url"), "tags": ex.get("tags")})
    # rank-type metrics: lower is better; others higher is better
    items.sort(key=lambda i: (i["metric"] == "rank", -(i["value"] or 0) if i["metric"] != "rank" else (i["value"] or 0)))
    return {"data": items[:limit], "meta": _meta(db, names, geo=geo or "WW", range=range)}


@router.get("/questions")
def questions(q: Optional[str] = None, limit: int = Query(50, ge=1, le=100), db: Session = Depends(get_db)):
    query = db.query(QuestionRow)
    if q:
        query = query.filter(func.lower(QuestionRow.keyword).contains(q.lower().strip()))
    rows = query.order_by(QuestionRow.captured_at.desc()).limit(limit).all()
    data = [{"text": r.text, "keyword": r.keyword, "url": r.source_url, "source": (r.extra or {}).get("source"),
             "prefix": (r.extra or {}).get("prefix")} for r in rows]
    return {"data": data, "meta": _meta(db, ["autocomplete"], q=q)}


@router.get("/videos")
def videos(q: Optional[str] = None, geo: Optional[str] = None, category: Optional[str] = None,
           limit: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)):
    query = db.query(VideoRow)
    if q:
        query = query.filter(func.lower(VideoRow.title).contains(q.lower().strip()))
    if geo and geo != "WW":
        query = query.filter(VideoRow.geo == geo)
    if category:
        query = query.filter(VideoRow.category == category)
    rows = query.order_by(VideoRow.captured_at.desc(), VideoRow.views.desc()).limit(limit * 3).all()
    seen, data = set(), []
    for r in rows:
        if (r.provider, r.video_id) in seen:
            continue
        seen.add((r.provider, r.video_id))
        data.append({"video_id": r.video_id, "title": r.title, "url": r.url, "channel": r.channel, "views": r.views,
                     "likes": r.likes, "geo": r.geo, "category": r.category, "provider": r.provider,
                     "published_at": r.published_at.isoformat() + "Z" if r.published_at else None})
        if len(data) >= limit:
            break
    return {"data": data, "meta": _meta(db, ["youtube", "youtube_rss"], geo=geo or "WW", category=category)}
