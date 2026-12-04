"""Weekly growth for third-party hashtag totals (U3b). Derived by us from successive stored weekly totals.
Needs two weeks of data. The source rounds totals (577.9M), so every row carries the rounding error as a share of the
total and a `reliable` flag: a growth smaller than twice the rounding step is reported but not marked reliable."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.instagram import PROVIDER_HASHTAG_IGNIX
from app.db.models import SignalRow


def _step(value: float) -> float:
    """Rounding step of a displayed total: 'x.xM' means 0.1M, 'xxxK' means 1K, bare numbers are exact."""
    if value >= 1_000_000_000:
        return 100_000_000.0
    if value >= 1_000_000:
        return 100_000.0
    if value >= 1_000:
        return 100.0 if value < 10_000 else 1_000.0 if value < 100_000 else 1_000.0
    return 1.0


def weekly_growth(db: Session, category: Optional[str] = None, limit: int = 50) -> List[Dict]:
    q = db.query(SignalRow).filter(SignalRow.provider == PROVIDER_HASHTAG_IGNIX, SignalRow.metric_name == "hashtag_posts_total")
    if category:
        q = q.filter(SignalRow.category == category)
    series: Dict[str, Dict] = defaultdict(dict)
    for r in q.order_by(SignalRow.captured_at).all():
        series[r.keyword][r.captured_at] = r.value
    out = []
    for kw, pts in series.items():
        weeks = sorted(pts)
        if len(weeks) < 2:
            continue
        cur, prev = pts[weeks[-1]], pts[weeks[-2]]
        if not prev:
            continue
        delta = cur - prev
        err = _step(cur) + _step(prev)
        out.append({"hashtag": kw, "total": cur, "previous": prev, "delta": delta, "growth_pct": round(delta / prev * 100, 4),
                    "weeks": len(weeks), "as_of": weeks[-1].isoformat() + "Z", "rounding_error": err,
                    "reliable": abs(delta) >= 2 * err, "metric_type": "derived", "source": "ignix (third-party, rounded totals)"})
    out.sort(key=lambda r: -r["growth_pct"])
    return out[:limit]
