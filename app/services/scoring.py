"""Pure scoring maths (no DB). Everything produced here is metric_type=derived."""
from __future__ import annotations

import math
from typing import List, Optional, Sequence


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def growth_pct(series: Sequence[float], window: Optional[int] = None) -> Optional[float]:
    """% change of the mean of the last `window` points vs the `window` before it.
    None when there is not enough data or the baseline is zero."""
    n = len(series)
    if n < 2:
        return None
    w = window or max(1, n // 2)
    if n < 2 * w:
        w = n // 2
    cur, prev = mean(series[-w:]), mean(series[-2 * w:-w])
    if prev <= 0:
        return None
    return round((cur - prev) / prev * 100, 2)


def ema(series: Sequence[float], span: int) -> List[float]:
    if not series:
        return []
    a = 2 / (span + 1)
    out = [series[0]]
    for x in series[1:]:
        out.append(a * x + (1 - a) * out[-1])
    return out


def momentum(series: Sequence[float], short: int = 3, long: int = 7) -> Optional[float]:
    """(EMA_short - EMA_long) / EMA_long on the latest point. Positive = accelerating."""
    if len(series) < 3:
        return None
    s, l = ema(series, short)[-1], ema(series, long)[-1]
    if l <= 0:
        return None
    return round((s - l) / l, 4)


def zscore(series: Sequence[float], min_baseline: int = 5) -> Optional[float]:
    """z-score of the latest point against everything before it."""
    if len(series) < min_baseline + 1:
        return None
    base, last = series[:-1], series[-1]
    m = mean(base)
    sd = math.sqrt(mean([(x - m) ** 2 for x in base]))
    if sd == 0:
        return None  # flat baseline: no meaningful z-score (never inf, it is not JSON safe)
    return round((last - m) / sd, 3)


def is_anomaly(z: Optional[float], threshold: float = 2.5) -> bool:
    return z is not None and z >= threshold


def topic_score(latest_normalised: Sequence[float], n_providers: int, points: int = 7) -> float:
    """0-100, derived. Mean of per-source normalised latest values (0..1) plus a cross-platform bonus.
    Each provider's own #1 normalises to 1.0, so ties are common; `points` (buckets seen, up to 7) adds a persistence
    weight so a topic seen on several days outranks a one-off snapshot with the same normalised value."""
    if not latest_normalised:
        return 0.0
    persistence = 0.7 + 0.3 * min(max(points, 1), 7) / 7
    base = mean(latest_normalised) * 90 * persistence
    bonus = min(max(n_providers - 1, 0), 3) * (10 / 3)
    return round(min(base + bonus, 100.0), 2)
