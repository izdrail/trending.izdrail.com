"""Roll raw signals up into hour/day snapshots (idempotent; safe to run every tick)."""
from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy import bindparam, text
from sqlalchemy.orm import Session

from app.core.logging import logger

_TRUNC = {"hour": "strftime('%Y-%m-%d %H:00:00', captured_at)", "day": "strftime('%Y-%m-%d 00:00:00', captured_at)"}


def rollup(db: Session, period: str, since: datetime) -> int:
    """Recompute buckets containing signals fetched since `since`. Returns buckets written. SQLite expression; the repository
    layer is the one place that would change for another database."""
    if period not in _TRUNC:
        raise ValueError(period)
    expr = _TRUNC[period]
    # Buckets touched by rows fetched since `since` (so backfilled history is rolled up too), recomputed in full.
    touched = [r[0] for r in db.execute(text(f"SELECT DISTINCT {expr} FROM signals WHERE fetched_at >= :since AND value IS NOT NULL"),
                                        {"since": since})]
    if not touched:
        return 0
    rows = db.execute(text(f"""
        SELECT topic_id, provider, metric_name, COALESCE(geo, '') AS geo, {expr} AS bucket,
               AVG(value) AS avg_v, MAX(value) AS max_v, COUNT(*) AS n
        FROM signals
        WHERE value IS NOT NULL AND {expr} IN :touched
        GROUP BY topic_id, provider, metric_name, COALESCE(geo, ''), {expr}
    """).bindparams(bindparam("touched", expanding=True)), {"touched": touched}).fetchall()
    written = 0
    for topic_id, provider, metric, geo, bucket, avg_v, max_v, n in rows:
        b = datetime.fromisoformat(bucket)
        db.execute(text("""
            INSERT INTO snapshots (topic_id, provider, metric_name, geo, period, bucket_start, avg_value, max_value, samples)
            VALUES (:t, :p, :m, :g, :per, :b, :a, :x, :n)
            ON CONFLICT (topic_id, provider, metric_name, geo, period, bucket_start)
            DO UPDATE SET avg_value = :a, max_value = :x, samples = :n
        """), {"t": topic_id, "p": provider, "m": metric, "g": geo, "per": period, "b": b, "a": avg_v, "x": max_v, "n": n})
        written += 1
    db.commit()
    logger.info("rollup %s: %s buckets", period, written)
    return written


def rollup_recent(db: Session, now: Optional[datetime] = None) -> dict:
    now = now or datetime.utcnow()
    return {"hour": rollup(db, "hour", now - timedelta(hours=48)), "day": rollup(db, "day", now - timedelta(days=3))}
