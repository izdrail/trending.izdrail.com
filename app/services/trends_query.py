"""Read side for /api/v2: turns snapshots into ranked topics, histories and comparisons.
All numbers returned here are derived or pass-through of stored metrics; nothing is invented."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from app.db.models import ProviderRun, Snapshot, Topic
from app.providers.registry import all_providers, provider_status
from app.services import scoring
from app.services.topics import normalize_keyword

RANGES = {"24h": ("hour", timedelta(hours=24)), "7d": ("day", timedelta(days=7)), "30d": ("day", timedelta(days=30)),
          "90d": ("day", timedelta(days=90)), "12m": ("day", timedelta(days=365))}


@dataclass
class Window:
    period: str
    start: datetime
    end: datetime
    label: str


def make_window(range_: str = "7d", now: Optional[datetime] = None) -> Window:
    if range_ not in RANGES:
        raise ValueError(f"range must be one of {sorted(RANGES)}")
    period, delta = RANGES[range_]
    now = now or datetime.utcnow()
    return Window(period, now - delta, now, range_)


#: Providers whose rows are evergreen totals (e.g. #fitness has 578M posts every week). They feed the dedicated
#: Instagram views and per-keyword history, never the general Trending ranking, where they would always sit on top.
SERIES_ONLY_PROVIDERS = ("instagram_hashtag_ignix",)


def _rows(db: Session, w: Window, topic_ids: Optional[List[int]] = None, geo: Optional[str] = None) -> List[Snapshot]:
    q = db.query(Snapshot).filter(Snapshot.period == w.period, Snapshot.bucket_start >= w.start)
    if topic_ids is None:
        q = q.filter(Snapshot.provider.notin_(SERIES_ONLY_PROVIDERS))
    if topic_ids is not None:
        q = q.filter(Snapshot.topic_id.in_(topic_ids))
    if geo and geo.upper() != "WW":
        q = q.filter(Snapshot.geo == geo.upper())
    return q.all()


PRESENCE_VALUE = 0.2   # a metric that never varies (e.g. Product Hunt "launches" = 1) says "present", not "popular"


def _normalise(rows: List[Snapshot]) -> Dict[Tuple[int, datetime], List[float]]:
    """Per provider+metric+geo scaled to 0..1 across everything in the window, so providers are comparable.
    value/peak for ordinary metrics; inverted for rank metrics (1 is best); constant metrics count as presence only."""
    peak: Dict[Tuple[str, str, str], float] = defaultdict(float)
    low: Dict[Tuple[str, str, str], float] = {}
    for r in rows:
        if r.avg_value is not None:
            k = (r.provider, r.metric_name, r.geo)
            peak[k] = max(peak[k], r.avg_value)
            low[k] = min(low.get(k, r.avg_value), r.avg_value)
    out: Dict[Tuple[int, datetime], List[float]] = defaultdict(list)
    for r in rows:
        k = (r.provider, r.metric_name, r.geo)
        p = peak[k]
        if r.avg_value is None or p <= 0:
            continue
        if low[k] == p:
            v = PRESENCE_VALUE
        elif r.metric_name == "rank":
            v = (p - r.avg_value + 1) / p
        else:
            v = r.avg_value / p
        out[(r.topic_id, r.bucket_start)].append(max(0.0, min(v, 1.0)))
    return out


def _topic_series(norm: Dict[Tuple[int, datetime], List[float]]) -> Dict[int, List[Tuple[datetime, float]]]:
    s: Dict[int, List[Tuple[datetime, float]]] = defaultdict(list)
    for (tid, b), vals in norm.items():
        s[tid].append((b, scoring.mean(vals)))
    for tid in s:
        s[tid].sort()
    return s


MIN_BASELINE = 0.05   # previous-period mean (0..1, share of the provider's peak) needed for a growth % to count
MIN_POINTS = 3


def credible_growth(vals: List[float]) -> bool:
    """Same rule for raw (un-normalised) series: scale by the series peak first."""
    peak = max(vals) if vals else 0
    return peak > 0 and _credible([v / peak for v in vals])


def _credible(vals: List[float]) -> bool:
    n = len(vals)
    if n < MIN_POINTS:
        return False
    w = max(1, n // 2)
    return scoring.mean(vals[-2 * w:-w]) >= MIN_BASELINE


def merge_similar(items: List[dict], threshold: float = 0.7) -> List[dict]:
    """The same story arrives under slightly different titles on different platforms ("NSA advises ..." on HN and
    "NSA Advises ... Post-Quantum" on Lobsters). Fold near-identical titles into one row: the strongest member leads,
    providers are unioned, and the cross-platform bonus (derived) is added for the extra sources."""
    from app.services.news_utils import cluster_titles
    if len(items) < 2:
        return items
    idx = cluster_titles([i["topic"] for i in items], threshold)
    import re
    groups: Dict[tuple, List[dict]] = defaultdict(list)
    for it, g in zip(items, idx):
        # "Launch 1" and "Launch 2", or "iOS 17" and "iOS 18", are different things: numbers must agree to merge
        nums = frozenset(re.findall(r"\d+", it["topic"]))
        groups[(g, nums)].append(it)
    out = []
    for members in groups.values():
        lead = max(members, key=lambda m: (m["score"], len(m["providers"])))
        if len(members) == 1:
            out.append(lead)
            continue
        union = sorted({p for m in members for p in m["providers"]})
        extra = max(0, len(union) - len(lead["providers"]))
        merged = dict(lead)
        merged["providers"] = union
        merged["score"] = round(min(100.0, lead["score"] + extra * (10 / 3)), 2)
        merged["also_seen_as"] = [m["topic"] for m in members if m is not lead and m["topic"] != lead["topic"]]
        merged["points"] = max(m["points"] for m in members)
        out.append(merged)
    return out


def ranked_topics(db: Session, range_: str = "7d", geo: Optional[str] = None, category: Optional[str] = None,
                  kind: str = "trending", limit: int = 20, now: Optional[datetime] = None,
                  period: Optional[str] = None) -> List[dict]:
    """kind: trending (score) | rising (growth desc) | declining (growth asc).
    period overrides the bucket size ("hour") so young datasets can still show movement inside a long window."""
    w = make_window(range_, now)
    if period:
        w = Window(period, w.start, w.end, range_)
    rows = _rows(db, w, geo=geo)
    if category:
        cat_ids = {t.id for t in db.query(Topic.id).filter(Topic.category == category)}
        rows = [r for r in rows if r.topic_id in cat_ids]
    providers_by_topic: Dict[int, set] = defaultdict(set)
    for r in rows:
        providers_by_topic[r.topic_id].add(r.provider)
    norm = _normalise(rows)
    series = _topic_series(norm)
    topics = {t.id: t for t in db.query(Topic).filter(Topic.id.in_(list(series) or [0]))}
    items = []
    for tid, pts in series.items():
        vals = [v for _, v in pts]
        latest_bucket = pts[-1][0]
        latest_vals = norm[(tid, latest_bucket)]
        g = scoring.growth_pct(vals)
        if g is not None and kind in ("rising", "declining") and not _credible(vals):
            g = None  # tiny or too-short baseline: a huge % off almost nothing is noise, not a mover
        z = scoring.zscore(vals)
        t = topics[tid]
        items.append({
            "topic": t.name, "slug": t.slug, "category": t.category,
            "score": scoring.topic_score(latest_vals, len(providers_by_topic[tid]), len(vals)),
            "growth_pct": g, "momentum": scoring.momentum(vals), "zscore": z, "anomaly": scoring.is_anomaly(z),
            "providers": sorted(providers_by_topic[tid]), "points": len(vals),
            "last_seen_at": latest_bucket.isoformat() + "Z", "metric_type": "derived",
        })
    if kind == "trending":
        items = merge_similar(items)
        items.sort(key=lambda i: (-i["score"], -len(i["providers"]), i["topic"]))
    elif kind == "rising":
        items = [i for i in items if i["growth_pct"] is not None and i["growth_pct"] > 0]
        items.sort(key=lambda i: -i["growth_pct"])
    elif kind == "declining":
        items = [i for i in items if i["growth_pct"] is not None and i["growth_pct"] < 0]
        items.sort(key=lambda i: i["growth_pct"])
    else:
        raise ValueError(kind)
    for n, i in enumerate(items[:limit], 1):
        i["rank"] = n
    return items[:limit]


def keyword_history(db: Session, keyword: str, range_: str = "30d", geo: Optional[str] = None,
                    now: Optional[datetime] = None) -> Optional[dict]:
    w = make_window(range_, now)
    t = db.query(Topic).filter(Topic.slug == normalize_keyword(keyword).replace(" ", "-")).first()
    if t is None:
        from app.db.models import TopicAlias
        a = db.query(TopicAlias).filter(TopicAlias.alias == normalize_keyword(keyword)).first()
        t = db.get(Topic, a.topic_id) if a else None
    if t is None:
        return None
    rows = _rows(db, w, [t.id], geo)
    by: Dict[Tuple[str, str], List[Snapshot]] = defaultdict(list)
    for r in rows:
        by[(r.provider, r.metric_name)].append(r)
    series = []
    types = _metric_types(db, t.id)
    for (prov, metric), rs in sorted(by.items()):
        agg: Dict[datetime, List[float]] = defaultdict(list)
        for r in rs:
            if r.avg_value is not None:
                agg[r.bucket_start].append(r.avg_value)
        pts = sorted((b.isoformat() + "Z", round(scoring.mean(v), 4)) for b, v in agg.items())
        series.append({"provider": prov, "metric_name": metric, "metric_type": types.get((prov, metric), "measured"),
                       "points": [[b, v] for b, v in pts],
                       "growth_pct": scoring.growth_pct([v for _, v in pts])})
    return {"topic": t.name, "slug": t.slug, "category": t.category, "series": series}


def _metric_types(db: Session, topic_id: int) -> Dict[Tuple[str, str], str]:
    from app.db.models import SignalRow
    q = db.query(SignalRow.provider, SignalRow.metric_name, SignalRow.metric_type).filter(SignalRow.topic_id == topic_id).distinct()
    return {(p, m): mt for p, m, mt in q}


def compare(db: Session, keywords: List[str], range_: str = "30d", geo: Optional[str] = None,
            now: Optional[datetime] = None) -> dict:
    """Per keyword: one normalised 0-100 series (mean of its provider series, each scaled to its own peak)."""
    out, missing, seen = [], [], set()
    for kw in keywords:
        if kw.strip().lower() in seen:
            continue  # duplicate chip: one series only
        seen.add(kw.strip().lower())
        h = keyword_history(db, kw, range_, geo, now)
        if not h or not h["series"]:
            missing.append(kw)
            continue
        buckets: Dict[str, List[float]] = defaultdict(list)
        for s in h["series"]:
            peak = max((v for _, v in s["points"]), default=0)
            if peak <= 0:
                continue
            for b, v in s["points"]:
                buckets[b].append(v / peak * 100)
        pts = [[b, round(scoring.mean(v), 2)] for b, v in sorted(buckets.items())]
        out.append({"keyword": h["topic"], "slug": h["slug"], "points": pts, "metric_type": "derived",
                    "growth_pct": scoring.growth_pct([v for _, v in pts])})
    return {"series": out, "missing": missing}


def source_meta(db: Session, now: Optional[datetime] = None) -> List[dict]:
    now = now or datetime.utcnow()
    out = []
    for p in all_providers():
        if provider_status(p).value != "available":
            continue
        last_ok = (db.query(ProviderRun).filter(ProviderRun.provider == p.name, ProviderRun.status == "ok")
                   .order_by(ProviderRun.finished_at.desc()).first())
        fin = last_ok.finished_at if last_ok else None
        age = (now - fin).total_seconds() / 60 if fin else None
        fresh = "never" if age is None else "fresh" if age <= p.default_interval_minutes * 1.5 else \
            "stale" if age <= p.default_interval_minutes * 6 else "very_stale"
        out.append({"provider": p.name, "last_ok_at": fin.isoformat() + "Z" if fin else None, "freshness": fresh})
    return out
