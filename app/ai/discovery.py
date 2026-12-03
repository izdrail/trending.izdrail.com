"""#19 Trend discovery, anomaly detection, topic clustering/dedupe. Deterministic maths over stored signals."""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.ai.grounding import RANGE_DAYS
from app.db.models import SignalRow, Topic
from app.services.scoring import growth_pct, is_anomaly, momentum, zscore
from app.services.topics import normalize_keyword

STOP = {"the", "a", "an", "of", "for", "and", "in", "on", "to", "vs", "is", "new"}


def _tokens(s: str) -> set:
    return {t for t in re.findall(r"\w+", normalize_keyword(s)) if t not in STOP}


def _stem(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") else t


def similar(a: str, b: str, threshold: float = 0.6) -> bool:
    na, nb = normalize_keyword(a), normalize_keyword(b)
    if na == nb:
        return True
    ta, tb = [_stem(t) for t in _tokens(a)], [_stem(t) for t in _tokens(b)]
    if not ta or not tb:
        return False

    def same(x: str, y: str) -> bool:
        return x == y or (min(len(x), len(y)) >= 4 and (x.startswith(y) or y.startswith(x)))

    inter = sum(1 for x in ta if any(same(x, y) for y in tb))
    union = len(ta) + len(tb) - inter
    return inter / union >= threshold or (min(len(ta), len(tb)) >= 2 and inter == min(len(ta), len(tb)))


def cluster_topics(items: List[dict], threshold: float = 0.6) -> List[dict]:
    """Group near-duplicate topic names. Each cluster keeps the highest-scored item as `lead`."""
    clusters: List[dict] = []
    for it in sorted(items, key=lambda x: -(x.get("score") or 0)):
        for c in clusters:
            if any(similar(it["topic"], m["topic"], threshold) for m in c["members"]):
                c["members"].append(it)
                break
        else:
            clusters.append({"lead": it, "members": [it]})
    return [{"lead": c["lead"]["topic"], "slug": c["lead"].get("slug"), "size": len(c["members"]),
             "members": [m["topic"] for m in c["members"]], "item": c["lead"]} for c in clusters]


def daily_series(rows: List[SignalRow]) -> List[float]:
    """Mean value per UTC day, oldest first."""
    days: Dict[str, List[float]] = {}
    for r in rows:
        if r.value is not None:
            days.setdefault(r.captured_at.strftime("%Y-%m-%d"), []).append(r.value)
    return [sum(v) / len(v) for _, v in sorted(days.items())]


def detect(db: Session, range_: str = "30d", category: Optional[str] = None, geo: Optional[str] = None,
           now: Optional[datetime] = None, threshold: float = 2.5, limit: int = 100) -> List[dict]:
    """Per topic/provider/metric: growth, momentum, z-score of latest day vs prior days. Evidence ids included."""
    now = now or datetime.utcnow()
    since = now - timedelta(days=RANGE_DAYS.get(range_, 30))
    q = (db.query(SignalRow, Topic).join(Topic, Topic.id == SignalRow.topic_id)
         .filter(SignalRow.captured_at >= since, SignalRow.value.isnot(None)))
    if category:
        q = q.filter(Topic.category == category)
    if geo and geo != "WW":
        q = q.filter(SignalRow.geo == geo)
    groups: Dict[tuple, List[SignalRow]] = {}
    topics: Dict[int, Topic] = {}
    for s, t in q.order_by(SignalRow.captured_at.asc()).limit(50000).all():
        groups.setdefault((t.id, s.provider, s.metric_name, s.metric_type), []).append(s)
        topics[t.id] = t
    out = []
    for (tid, prov, metric, mtype), rows in groups.items():
        series = daily_series(rows)
        if len(series) < 3:
            continue
        z = zscore(series)
        if z is not None and z in (float("inf"), float("-inf")):
            z = None
        g = growth_pct(series)
        from app.services.trends_query import credible_growth
        if g is not None and not credible_growth(series):
            g = None  # same noise rule as /rising: tiny baseline is not a real mover
        t = topics[tid]
        out.append({
            "topic": t.name, "slug": t.slug, "topic_id": tid, "category": t.category, "provider": prov,
            "metric_name": metric, "metric_type": mtype, "days": len(series), "latest": round(series[-1], 2),
            "growth_pct": g, "momentum": momentum(series), "zscore": z, "anomaly": is_anomaly(z, threshold),
            "score": max(g or 0, 0) + max(z or 0, 0) * 10,
            "source": {"type": "signal", "id": rows[-1].id, "url": rows[-1].source_url},
        })
    out.sort(key=lambda x: -x["score"])
    return out[:limit]


def discover(db: Session, range_: str = "7d", category: Optional[str] = None, geo: Optional[str] = None,
             limit: int = 10, now: Optional[datetime] = None) -> dict:
    """Rising topics, clustered so duplicates ('rust lang' / 'rust language') show once."""
    found = [d for d in detect(db, range_, category, geo, now) if (d["growth_pct"] or 0) > 0 or d["anomaly"]]
    best: Dict[int, dict] = {}
    for d in found:
        if d["topic_id"] not in best:
            best[d["topic_id"]] = d
    clusters = cluster_topics(list(best.values()))[:limit]
    items = []
    for c in clusters:
        it = c["item"]
        items.append({"topic": c["lead"], "slug": c["slug"], "also_seen_as": [m for m in c["members"] if m != c["lead"]],
                      "category": it["category"], "provider": it["provider"], "metric_type": it["metric_type"],
                      "growth_pct": it["growth_pct"], "zscore": it["zscore"], "anomaly": it["anomaly"],
                      "sources": [it["source"]]})
    return {"items": items, "range": range_, "basis": "stored signals only; growth and z-score computed from rows"}
