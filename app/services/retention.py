"""Keep the database bounded. Day snapshots (used for 7d..12m charts) are never pruned here."""
from datetime import datetime, timedelta
from typing import Dict, Optional

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logging import logger
from app.db.models import ProviderRun, SignalRow, Snapshot


def prune(db: Session, now: Optional[datetime] = None) -> Dict[str, int]:
    now = now or datetime.utcnow()
    day_cut = (now - timedelta(days=settings.RETENTION_SIGNALS_DAYS)).replace(hour=0, minute=0, second=0, microsecond=0)
    out = {
        "signals": db.query(SignalRow).filter(SignalRow.captured_at < day_cut).delete(synchronize_session=False),
        "hour_snapshots": db.query(Snapshot).filter(
            Snapshot.period == "hour",
            Snapshot.bucket_start < now - timedelta(days=settings.RETENTION_HOUR_SNAPSHOTS_DAYS)).delete(synchronize_session=False),
        "provider_runs": db.query(ProviderRun).filter(
            ProviderRun.started_at < now - timedelta(days=settings.RETENTION_RUNS_DAYS),
            ProviderRun.status != "running").delete(synchronize_session=False),
    }
    db.commit()
    if any(out.values()):
        logger.info("retention pruned %s", out)
    return out
