from datetime import datetime, timedelta

from app.db.models import ProviderRun, SignalRow, Snapshot
from app.db.repository import save_result
from app.providers.dto import CollectionResult, MetricType, Signal
from app.services.retention import prune
from app.services.rollup import rollup_recent

NOW = datetime(2026, 12, 3, 12, 0)


def test_prune_old_signals_hour_snapshots_and_runs_but_keeps_day_snapshots(db):
    sigs = [Signal(provider="p", keyword="k", metric_name="m", metric_type=MetricType.MEASURED, value=1,
                   captured_at=NOW - timedelta(days=d)) for d in (0, 10, 200)]
    save_result(db, CollectionResult(signals=sigs))
    rollup_recent(db, datetime.utcnow())  # rolls what was just fetched
    db.add(ProviderRun(provider="p", started_at=NOW - timedelta(days=40), finished_at=NOW - timedelta(days=40), status="ok"))
    db.add(ProviderRun(provider="p", started_at=NOW - timedelta(days=1), finished_at=NOW, status="ok"))
    db.commit()
    day_before = db.query(Snapshot).filter(Snapshot.period == "day").count()
    out = prune(db, NOW)
    assert out["signals"] == 1 and out["provider_runs"] == 1
    assert db.query(SignalRow).count() == 2
    assert db.query(Snapshot).filter(Snapshot.period == "day").count() == day_before
    assert db.query(Snapshot).filter(Snapshot.period == "hour", Snapshot.bucket_start < NOW - timedelta(days=14)).count() == 0
