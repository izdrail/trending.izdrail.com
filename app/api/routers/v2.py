"""/api/v2 read endpoints owned by lane A. Controllers: parse, call services, wrap in the envelope. No external calls."""
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.core.categories import CATEGORIES
from app.db.session import get_db
from app.services import news as news_svc
from app.services import trends_query as tq
from app.db.models import QuestionRow, SignalRow
from sqlalchemy import func

SOCIAL = ("hackernews", "devto", "stackexchange", "lobsters", "producthunt", "mastodon", "bluesky", "reddit", "youtube")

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


def _news_by_words(db: Session, kw: str, limit: int = 5) -> list:
    """A long keyword (an article-like title) rarely appears verbatim in another headline. Fall back to its distinctive
    words, and only keep articles whose title matches at least two of them (one if the keyword has only one)."""
    words = sorted(_words(kw), key=lambda w: -len(w))[:4]
    if not words:
        return []
    need = 2 if len(words) > 1 else 1
    found = {}
    for w in words:
        for n in news_svc.list_news(db, q=w, sort="latest", limit=20):
            found.setdefault(n["id"], n)
    scored = [(sum(1 for w in words if w in _words(n["title"])), n) for n in found.values()]
    keep = [n for c, n in sorted(scored, key=lambda x: -x[0]) if c >= need]
    return keep[:limit]


def _related(db: Session, kw: str) -> dict:
    """Stored-only context for a keyword: news, questions and social mentions. Empty lists mean nothing collected."""
    news = news_svc.list_news(db, q=kw, sort="latest", limit=5)
    if not news:
        news = _news_by_words(db, kw)
    qs = db.query(QuestionRow).filter(func.lower(QuestionRow.keyword).contains(kw.lower().strip())) \
        .order_by(QuestionRow.captured_at.desc()).limit(10).all()
    soc = db.query(SignalRow).filter(func.lower(SignalRow.keyword).contains(kw.lower().strip()),
                                     SignalRow.provider.in_(SOCIAL)).order_by(SignalRow.captured_at.desc()).limit(10).all()
    return {"news": news,
            "questions": [{"text": r.text, "url": r.source_url} for r in qs],
            "social": [{"platform": r.provider, "title": r.keyword, "url": r.source_url, "metric": r.metric_name,
                        "metric_type": r.metric_type, "value": r.value} for r in soc]}


_STOP = {"the", "and", "for", "with", "how", "what", "why", "who", "are", "was", "can", "you", "your", "from", "this", "that", "new", "linked", "says", "said", "after", "about", "into", "over", "report", "reports", "more", "than", "have", "has", "not", "all", "its", "his", "her"}


def _words(text: str) -> set:
    import re
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 2 and w not in _STOP}


def _contract_fields(db: Session, h: Optional[dict], summary: Optional[dict]) -> dict:
    """Fields the frozen contract promises for /keyword/{kw}; always present, empty when nothing is stored."""
    from app.db.models import Snapshot, Topic
    out = {"summary_stats": {}, "related": [], "rising_queries": [], "geo_breakdown": [], "providers": []}
    if not h:
        return out
    out["providers"] = sorted({s["provider"] for s in h.get("series", [])})
    if summary:
        out["summary_stats"] = {k: summary.get(k) for k in ("score", "growth_pct", "momentum", "zscore", "rank") if summary.get(k) is not None}
    t = db.query(Topic).filter(Topic.slug == h["slug"]).first()
    if t is None:
        return out
    if t.category:
        peers = tq.ranked_topics(db, "30d", None, t.category, "trending", 100)
        mine = _words(t.name)
        out["related"] = [{"topic": p["topic"], "slug": p["slug"], "score": p["score"]} for p in peers
                          if p["slug"] != t.slug and mine & _words(p["topic"])][:5]  # same category AND a shared word, else empty
    rq = (db.query(SignalRow).filter(SignalRow.provider == "google_trends_interest",
                                     SignalRow.metric_name == "related_rising_growth_pct")
          .order_by(SignalRow.captured_at.desc()).limit(200).all())
    seen = set()
    for r in rq:
        if (r.extra or {}).get("parent", "").lower() == t.name.lower() and r.keyword not in seen:
            seen.add(r.keyword)
            out["rising_queries"].append({"query": r.keyword, "growth_pct": r.value})
    geo_rows = (db.query(Snapshot.geo, func.max(Snapshot.avg_value)).filter(Snapshot.topic_id == t.id, Snapshot.geo != "",
                                                                           Snapshot.period == "day").group_by(Snapshot.geo).all())
    out["geo_breakdown"] = [{"geo": g, "value": round(v, 2)} for g, v in geo_rows if v is not None]
    return out


@router.get("/keyword/{kw}")
def keyword(kw: str, range: str = Query("30d", pattern="^(24h|7d|30d|90d|12m)$"),
            geo: Optional[str] = GEO_Q, db: Session = Depends(get_db)):
    """Contract fields (summary_stats, related, rising_queries, geo_breakdown, providers) plus history, news, questions, social."""
    h = tq.keyword_history(db, kw, range, geo)
    related = _related(db, kw)
    if h is None:
        return envelope(db, {"topic": kw, "known": False, **_contract_fields(db, None, None), **related}, range=range, geo=geo or "WW")
    ranked = [i for i in tq.ranked_topics(db, range, geo, None, "trending", 100) if i["slug"] == h["slug"]]
    summary = ranked[0] if ranked else None
    return envelope(db, {**h, "known": True, "summary": summary, **_contract_fields(db, h, summary), **related},
                    range=range, geo=geo or "WW")


@router.get("/compare")
def compare(keywords: str = Query(..., description="comma separated, 2-5"),
            range: str = Query("30d", pattern="^(24h|7d|30d|90d|12m)$"),
            geo: Optional[str] = GEO_Q, db: Session = Depends(get_db)):
    kws: List[str] = [k.strip() for k in keywords.split(",") if k.strip()]
    if not 2 <= len(kws) <= 5:
        raise HTTPException(status_code=422, detail="provide 2-5 keywords")
    return envelope(db, tq.compare(db, kws, range, geo), range=range, geo=geo or "WW")
