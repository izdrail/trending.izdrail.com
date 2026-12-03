import asyncio
from datetime import datetime, timedelta

import httpx

from app.db.models import ProviderRun, SignalRow
from app.db.session import SessionLocal
from app.jobs.scheduler import Scheduler
from app.providers.base import Capabilities, Provider
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.http import HttpClient


def http():
    return HttpClient(transport=httpx.MockTransport(lambda r: httpx.Response(200)))


def make(registry, name, fail=False, interval=10, env=(), blocker=None):
    class P(Provider):
        capabilities = Capabilities(trending=True)

        async def collect(self, ctx):
            if fail:
                raise RuntimeError("boom")
            return CollectionResult(signals=[Signal(provider=name, keyword="k", metric_name="m",
                                                    metric_type=MetricType.MEASURED, value=1,
                                                    captured_at=datetime.utcnow().replace(microsecond=0))])

    P.name, P.display_name, P.default_interval_minutes, P.required_env, P.blocker = name, name, interval, env, blocker
    registry.register(P)
    return P


def sched(env=None):
    return Scheduler(SessionLocal, http_factory=http, env=env if env is not None else {})


def test_run_ok_records_run_and_data(db, clean_registry):
    make(clean_registry, "okp")
    run = asyncio.run(sched().run_provider("okp"))
    assert run.status == "ok" and run.items == 1
    assert db.query(SignalRow).count() == 1
    assert db.query(ProviderRun).count() == 1


def test_failure_is_recorded_not_raised(db, clean_registry):
    make(clean_registry, "badp", fail=True)
    run = asyncio.run(sched().run_provider("badp"))
    assert run.status == "failed" and "boom" in run.error


def test_tick_runs_only_due_and_backs_off(db, clean_registry):
    make(clean_registry, "badp", fail=True, interval=10)
    s = sched()
    assert asyncio.run(s.tick()) == ["badp"]
    t0 = datetime.utcnow()
    # not due again within the interval
    assert asyncio.run(s.tick(t0 + timedelta(minutes=5))) == []
    # one failure => 2x interval (20 min)
    assert asyncio.run(s.tick(t0 + timedelta(minutes=15))) == []
    assert asyncio.run(s.tick(t0 + timedelta(minutes=21))) == ["badp"]
    # two failures => 4x (40 min) from the last attempt
    assert asyncio.run(s.tick(t0 + timedelta(minutes=39))) == []
    assert asyncio.run(s.tick(t0 + timedelta(minutes=41))) == ["badp"]


def test_success_resets_backoff(db, clean_registry):
    make(clean_registry, "okp", interval=10)
    s = sched()
    asyncio.run(s.tick())
    assert asyncio.run(s.tick(datetime.utcnow() + timedelta(minutes=11))) == ["okp"]


def test_missing_credentials_never_run(db, clean_registry):
    make(clean_registry, "needkey", env=("NEEDKEY_API_KEY",))
    s = sched(env={})
    assert asyncio.run(s.tick()) == []
    assert db.query(ProviderRun).count() == 0
    s2 = sched(env={"NEEDKEY_API_KEY": "x"})
    assert asyncio.run(s2.tick()) == ["needkey"]


def test_blocked_and_disabled_never_run(db, clean_registry):
    make(clean_registry, "blk", blocker="no public API")
    make(clean_registry, "off")
    s = sched(env={"PROVIDER_OFF_ENABLED": "false"})
    assert asyncio.run(s.tick()) == []


def test_stale_running_rows_recovered(db, clean_registry):
    db.add(ProviderRun(provider="x", started_at=datetime.utcnow(), status="running"))
    db.commit()
    assert sched().recover_stale_runs() == 1
    db.expire_all()
    assert db.query(ProviderRun).one().status == "failed"
