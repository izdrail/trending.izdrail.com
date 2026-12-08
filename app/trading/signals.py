"""Attention signals from forum mentions. Display-only: a signal never creates an order."""
from __future__ import annotations

from typing import Dict, List, Optional

MIN_MENTIONS = 10
MODERATE, STRONG, EXTREME = 1.5, 2.5, 5.0


def aggregate_mentions(rows: List[dict]) -> List[dict]:
    """Combine the per-source rows into one row per ticker, re-ranked by mentions."""
    by: Dict[str, dict] = {}
    for r in rows:
        t = r.get("ticker")
        if not t:
            continue
        p = by.setdefault(t, {**r, "mentions": 0, "mentions24hAgo": 0, "upvotes": 0, "source": "Combined tracked forums"})
        p["mentions"] += int(r.get("mentions") or 0)
        p["mentions24hAgo"] += int(r.get("mentions24hAgo") or 0)
        p["upvotes"] += int(r.get("upvotes") or 0)
    out = sorted(by.values(), key=lambda x: x["mentions"], reverse=True)
    for i, r in enumerate(out):
        r["rank"] = i + 1
    return out


def check_signal(m: dict) -> Optional[dict]:
    """mentions >= 1.5x the 24h-ago count and more than MIN_MENTIONS (strictly: at least MIN_MENTIONS, as before)."""
    cur, prev = int(m.get("mentions") or 0), int(m.get("mentions24hAgo") or 0)
    if cur < MIN_MENTIONS or prev == 0:
        return None
    ratio = cur / prev
    if ratio < MODERATE:
        return None
    strength = "extreme" if ratio >= EXTREME else "strong" if ratio >= STRONG else "moderate"
    return {"ticker": m["ticker"], "name": m.get("name"), "mentions": cur, "baseline": prev,
            "ratio": round(ratio, 1), "strength": strength, "direction": "attention-up"}


def scan(mentions: List[dict], limit: int = 10) -> List[dict]:
    sigs = [s for s in (check_signal(m) for m in mentions) if s]
    sigs.sort(key=lambda s: s["ratio"], reverse=True)
    return sigs[:limit]
