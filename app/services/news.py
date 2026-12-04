"""News service (lane B): reads stored articles, de-duplicates and clusters multi-publication stories, builds the
v2 response envelope. No external HTTP here; providers fill the tables."""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

from sqlalchemy import case, func, or_
from sqlalchemy.orm import Session

from app.core.categories import CATEGORIES
from app.db.models import ArticleRow, ProviderRun, SignalRow
from app.services.news_utils import cluster_titles, similar, tokens
from app.services.topics import normalize_keyword

RANGES = {"24h": timedelta(hours=24), "7d": timedelta(days=7), "30d": timedelta(days=30),
          "90d": timedelta(days=90), "12m": timedelta(days=365)}
NEWS_PROVIDERS = ("google_news", "google_trends", "gdelt")
CANDIDATE_CAP = 600


def freshness(last_ok: Optional[datetime], interval_min: int, now: datetime) -> str:
    if last_ok is None:
        return "never"
    age = (now - last_ok).total_seconds() / 60
    return "fresh" if age <= interval_min * 1.5 else ("stale" if age <= interval_min * 6 else "very_stale")


def sources_meta(db: Session, providers=NEWS_PROVIDERS, metric_type: str = "index") -> List[dict]:
    from app.providers.registry import get_provider
    now = datetime.utcnow()
    out = []
    for name in providers:
        last = (db.query(ProviderRun).filter(ProviderRun.provider == name, ProviderRun.status == "ok")
                .order_by(ProviderRun.finished_at.desc()).first())
        p = get_provider(name)
        out.append({"provider": name, "metric_type": metric_type,
                    "last_ok_at": (last.finished_at.isoformat() + "Z") if last and last.finished_at else None,
                    "freshness": freshness(last.finished_at if last else None, p.default_interval_minutes if p else 60, now)})
    return out


def resolve_window(range_: Optional[str], date_from: Optional[date], date_to: Optional[date]):
    """Return (start, end) naive UTC datetimes. from/to override range."""
    end = datetime.combine(date_to, datetime.max.time()) if date_to else None
    if date_from:
        return datetime.combine(date_from, datetime.min.time()), end
    return datetime.utcnow() - RANGES.get(range_ or "7d", RANGES["7d"]), end


def _item(r: ArticleRow, members: List[ArticleRow]) -> dict:
    pubs = sorted({m.source for m in members if m.source})
    return {"id": r.id, "title": r.title, "url": r.url, "source": r.source,
            "published_at": (r.published_at.isoformat() + "Z") if r.published_at else None,
            "keyword": r.keyword, "category": r.category, "country": r.country, "language": r.language,
            "cluster_key": r.cluster_key, "cluster_size": len(members), "publishers": pubs, "provider": r.provider}


def dedupe(rows: List[ArticleRow]) -> List[ArticleRow]:
    """Same publisher + same normalised title is one article (the same story arrives via several geo feeds)."""
    seen, out = set(), []
    for r in rows:
        k = (normalize_keyword(r.source or ""), normalize_keyword(r.title)[:120])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def cluster_rows(rows: List[ArticleRow], threshold: float = 0.6) -> List[List[ArticleRow]]:
    idx = cluster_titles([r.title for r in rows], threshold)
    groups: Dict[int, List[ArticleRow]] = defaultdict(list)
    for r, i in zip(rows, idx):
        groups[i].append(r)
    return list(groups.values())


def query_articles(db: Session, q: Optional[str], category: Optional[str], geo: Optional[str], lang: Optional[str],
                   start: Optional[datetime], end: Optional[datetime], provider: Optional[str] = None) -> List[ArticleRow]:
    qry = db.query(ArticleRow)
    if q:
        like = f"%{q.strip().lower()}%"
        qry = qry.filter(or_(func.lower(ArticleRow.title).like(like), func.lower(ArticleRow.keyword).like(like)))
    if category:
        qry = qry.filter(ArticleRow.category == category)
    if geo and geo.upper() != "WW":
        qry = qry.filter(ArticleRow.country == geo.upper())
    if lang:
        qry = qry.filter(ArticleRow.language == lang.lower())
    if provider:
        qry = qry.filter(ArticleRow.provider == provider)
    # unknown publication time falls back to fetch time so rows without a date are not silently hidden
    when = func.coalesce(ArticleRow.published_at, ArticleRow.fetched_at)
    if start:
        qry = qry.filter(when >= start)
    if end:
        qry = qry.filter(when <= end)
    return qry.order_by(when.desc()).limit(CANDIDATE_CAP).all()


def list_news(db: Session, q=None, category=None, geo=None, lang=None, start=None, end=None,
              sort: str = "latest", limit: int = 20, provider=None) -> List[dict]:
    rows = dedupe(query_articles(db, q, category, geo, lang, start, end, provider))
    clusters = cluster_rows(rows)
    items = []
    for members in clusters:
        head = max(members, key=lambda m: (m.published_at or m.fetched_at))
        items.append((_item(head, members), members))
    if sort == "trending":
        items.sort(key=lambda t: (len(t[0]["publishers"]), t[0]["cluster_size"], t[0]["published_at"] or ""), reverse=True)
    else:
        items.sort(key=lambda t: t[0]["published_at"] or "", reverse=True)
    return [i for i, _ in items[:limit]]


TITLE_SORTS = {
    "title": ArticleRow.title, "source": ArticleRow.source, "category": ArticleRow.category,
    "keyword": ArticleRow.keyword, "provider": ArticleRow.provider, "published": ArticleRow.published_at,
}


def list_titles(db: Session, q=None, source=None, sort: str = "published", direction: str = "desc",
                limit: int = 100, offset: int = 0, category=None):
    # Raw stored titles (no dedupe/cluster) for the Titles table: sortable columns, source + category
    # filters, offset paging. Empty values sort last in both directions; id is the stable tie-break
    # so pages never overlap or skip rows while scrolling.
    qry = db.query(ArticleRow)
    if q:
        qry = qry.filter(ArticleRow.title.ilike(f"%{q}%"))
    if source:
        qry = qry.filter(ArticleRow.source == source)
    if category:
        qry = qry.filter(ArticleRow.category == category)
    total = qry.count()
    col = TITLE_SORTS.get(sort, ArticleRow.published_at)
    order = col.asc() if direction == "asc" else col.desc()
    empty_last = case((col.is_(None), 1), (col == "", 1), else_=0) if sort != "published" else case((col.is_(None), 1), else_=0)
    rows = qry.order_by(empty_last, order, ArticleRow.id.desc()).offset(offset).limit(limit).all()
    return total, [_item(r, [r]) for r in rows]


def title_categories(db: Session):
    rows = (db.query(ArticleRow.category, func.count(ArticleRow.id))
            .filter(ArticleRow.category.isnot(None), ArticleRow.category != "")
            .group_by(ArticleRow.category)
            .order_by(func.count(ArticleRow.id).desc(), ArticleRow.category).all())
    return [{"category": c, "articles": n} for c, n in rows]


def title_sources(db: Session, limit: int = 500):
    rows = (db.query(ArticleRow.source, func.count(ArticleRow.id))
            .filter(ArticleRow.source.isnot(None))
            .group_by(ArticleRow.source)
            .order_by(func.count(ArticleRow.id).desc(), ArticleRow.source)
            .limit(limit).all())
    return [{"source": s, "articles": c} for s, c in rows]


def related_stories(db: Session, article_id: int, limit: int = 20) -> Optional[dict]:
    base = db.get(ArticleRow, article_id)
    if base is None:
        return None
    when = base.published_at or base.fetched_at
    rows = query_articles(db, None, None, None, None, when - timedelta(days=7), when + timedelta(days=7))
    bt = tokens(base.title)
    same, related = [], []
    for r in rows:
        if r.id == base.id:
            continue
        t = tokens(r.title)
        if similar(bt, t, 0.6):
            same.append(r)
        elif (base.keyword and r.keyword == base.keyword) or similar(bt, t, 0.3):
            related.append(r)
    same, related = dedupe(same), dedupe(related)
    f = lambda rs: [_item(r, [r]) for r in rs[:limit]]  # noqa: E731
    return {"article": _item(base, [base] + same), "same_story": f(same), "related": f(related)}


def news_volume(db: Session, q: Optional[str], start: datetime) -> List[dict]:
    """Series for one keyword: GDELT share of global news (measured) and our own stored article count per day
    (derived). Empty list when neither exists; the UI shows an empty state from meta.sources."""
    if not q:  # overall coverage: stored articles per day, all topics
        day = func.date(func.coalesce(ArticleRow.published_at, ArticleRow.fetched_at))
        rows = (db.query(day, func.count(ArticleRow.id))
                .filter(func.coalesce(ArticleRow.published_at, ArticleRow.fetched_at) >= start)
                .group_by(day).order_by(day).all())
        return [{"provider": "stored_articles", "metric_name": "articles_per_day", "metric_type": "derived",
                 "points": [[f"{d}T00:00:00Z", n] for d, n in rows]}] if rows else []
    norm = normalize_keyword(q)
    series = []
    sig = (db.query(SignalRow).filter(SignalRow.provider == "gdelt", SignalRow.metric_name == "news_volume_pct",
                                      func.lower(SignalRow.keyword) == norm, SignalRow.captured_at >= start)
           .order_by(SignalRow.captured_at).all())
    if sig:
        series.append({"provider": "gdelt", "metric_name": "news_volume_pct", "metric_type": "measured",
                       "points": [[s.captured_at.isoformat() + "Z", s.value] for s in sig]})
    day = func.date(func.coalesce(ArticleRow.published_at, ArticleRow.fetched_at))
    like = f"%{norm}%"
    rows = (db.query(day, func.count(ArticleRow.id))
            .filter(or_(func.lower(ArticleRow.title).like(like), func.lower(ArticleRow.keyword) == norm),
                    func.coalesce(ArticleRow.published_at, ArticleRow.fetched_at) >= start)
            .group_by(day).order_by(day).all())
    if rows:
        series.append({"provider": "stored_articles", "metric_name": "articles_per_day", "metric_type": "derived",
                       "points": [[f"{d}T00:00:00Z", n] for d, n in rows]})
    return series


def envelope(db: Session, data, geo=None, range_=None, category=None, providers=NEWS_PROVIDERS, **extra) -> dict:
    meta = {"geo": (geo or "WW").upper(), "range": range_, "category": category,
            "generated_at": datetime.utcnow().replace(microsecond=0).isoformat() + "Z", "sources": sources_meta(db, providers)}
    meta.update(extra)
    return {"data": data, "meta": meta}
