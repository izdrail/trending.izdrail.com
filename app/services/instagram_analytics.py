"""Pure Instagram analytics (U2). No DB, no network: functions over (timestamp, value) series.
Every result is derived from stored observations and says so. Each function returns None (never 0, never a guess) when
the data cannot support the number, and each reports the sample size it used so the API can show it.
A series is a list of (datetime, float) points in any order."""
from __future__ import annotations

from datetime import datetime
from math import sqrt
from statistics import mean, pstdev
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Point = Tuple[datetime, float]
MIN_POINTS_GROWTH = 2
MIN_POINTS_ACCEL = 3
MIN_POINTS_ZSCORE = 5
MIN_POINTS_EMERGING = 4
MIN_BASELINE_VALUE = 1.0   # a growth % off a base below this is noise


def _clean(series: Iterable[Point]) -> List[Point]:
    pts = sorted(((t, float(v)) for t, v in series if v is not None), key=lambda p: p[0])
    out: List[Point] = []
    for t, v in pts:  # one point per timestamp: last wins
        if out and out[-1][0] == t:
            out[-1] = (t, v)
        else:
            out.append((t, v))
    return out


def growth(series: Iterable[Point], min_base: float = MIN_BASELINE_VALUE) -> Optional[Dict]:
    """Change between the last two points. pct is None when the previous value is below min_base (no division by ~0)."""
    p = _clean(series)
    if len(p) < MIN_POINTS_GROWTH:
        return None
    (t0, v0), (t1, v1) = p[-2], p[-1]
    hours = (t1 - t0).total_seconds() / 3600
    pct = round((v1 - v0) / v0 * 100, 4) if v0 >= min_base else None
    return {"delta": v1 - v0, "pct": pct, "per_hour": (v1 - v0) / hours if hours > 0 else None,
            "from": t0.isoformat(), "to": t1.isoformat(), "n": len(p), "metric_type": "derived"}


def acceleration(series: Iterable[Point]) -> Optional[Dict]:
    """Change in per-hour velocity between the last two intervals. Needs 3 points and positive time gaps."""
    p = _clean(series)
    if len(p) < MIN_POINTS_ACCEL:
        return None
    (ta, va), (tb, vb), (tc, vc) = p[-3], p[-2], p[-1]
    h1, h2 = (tb - ta).total_seconds() / 3600, (tc - tb).total_seconds() / 3600
    if h1 <= 0 or h2 <= 0:
        return None
    v1, v2 = (vb - va) / h1, (vc - vb) / h2
    return {"velocity_prev": v1, "velocity_now": v2, "acceleration": v2 - v1, "n": len(p), "metric_type": "derived"}


def zscore(series: Iterable[Point]) -> Optional[Dict]:
    """How unusual the latest value is against the earlier points. Needs 5 points; None when history is flat (no spread)."""
    p = _clean(series)
    if len(p) < MIN_POINTS_ZSCORE:
        return None
    hist = [v for _, v in p[:-1]]
    sd = pstdev(hist)
    if sd == 0:
        return None
    return {"z": round((p[-1][1] - mean(hist)) / sd, 4), "baseline_mean": mean(hist), "n": len(p), "metric_type": "derived"}


def momentum(series: Iterable[Point], window: int = 3) -> Optional[Dict]:
    """Mean of the last `window` values over the mean of the `window` before. Needs 2*window points. Ratio above 1 = rising."""
    p = _clean(series)
    if window < 1 or len(p) < 2 * window:
        return None
    recent = mean(v for _, v in p[-window:])
    prior = mean(v for _, v in p[-2 * window:-window])
    if prior < MIN_BASELINE_VALUE:
        return None
    return {"ratio": round(recent / prior, 4), "recent_mean": recent, "prior_mean": prior, "window": window, "n": len(p), "metric_type": "derived"}


def rank_movement(ranks: Iterable[Point]) -> Optional[Dict]:
    """Rank series (1 is best). Positive `moved_up` means it climbed. `new` when the previous point has no rank is the caller's call."""
    p = _clean(ranks)
    if len(p) < 2:
        return None
    return {"moved_up": p[-2][1] - p[-1][1], "rank": p[-1][1], "previous_rank": p[-2][1], "n": len(p), "metric_type": "derived"}


def emerging_score(counts: Sequence[Point], min_total: float = 5.0) -> Optional[Dict]:
    """Emerging = recent counts far above an earlier near-zero baseline, with enough volume to not be a one-off.
    score = (recent mean - baseline mean) / sqrt(baseline mean + 1)  (a Poisson-style lift). Needs 4 points and
    `min_total` mentions in the recent half; otherwise None. The score ranks candidates; it is not a probability."""
    p = _clean(counts)
    if len(p) < MIN_POINTS_EMERGING:
        return None
    half = len(p) // 2
    base, rec = [v for _, v in p[:half]], [v for _, v in p[half:]]
    if sum(rec) < min_total:
        return None
    b, r = mean(base), mean(rec)
    return {"score": round((r - b) / sqrt(b + 1), 4), "baseline_mean": b, "recent_mean": r, "recent_total": sum(rec),
            "n": len(p), "metric_type": "derived"}
