"""Step 3 tests: sync engine + scheduler, plus review notes (excluded-site
discovery guard, 401 hygiene per provider, secret-free stored errors)."""
import threading

import httpx
import pytest

from app.traffic import models as m
from app.traffic import sync as engine
from app.traffic.providers.base import (
    GscDayRow, GscDimRow, HealthResult, PropertyInfo, ProviderError,
)
from app.traffic.providers import bing as bing_mod
from app.traffic.providers import cloudflare as cf_mod
from app.traffic.providers import google as google_mod
from app.traffic.providers import yandex as yandex_mod
from app.traffic.scheduler import TrafficScheduler


class StubGsc:
    name = "gsc"

    def __init__(self, props=(), daily=(), dims=None):
        self._props = list(props)
        self._daily = list(daily)
        self._dims = dims or {}  # {dim: [rows]}

    def health(self):
        return HealthResult(True, "ok")

    def list_properties(self):
        return self._props

    def daily_metrics(self, prop, f, t):
        return self._daily

    def dimension_rows(self, prop, dim, f, t):
        return list(self._dims.get(dim, []))


class FailingProvider:
    def __init__(self, exc):
        self._exc = exc

    def list_properties(self):
        raise self._exc


def _website(db, domain="example.com"):
    w = m.TrWebsite(domain=domain, display_name=domain)
    db.add(w)
    db.commit()
    return w


def test_discovery_skips_excluded_domains(db):
    gsc = StubGsc(props=[
        PropertyInfo("sc-domain:example.com", "example.com", "domain"),
        PropertyInfo("sc-domain:bmwtutorials.com", "bmwtutorials.com", "domain"),
        PropertyInfo("sc-domain:ourrainwater.com", "ourrainwater.com", "domain"),
        PropertyInfo("https://shop.bmwtutorials.com/", "shop.bmwtutorials.com", "url-prefix"),
    ])
    providers = {"gsc": gsc, "ga4": StubGsc(), "bing": StubGsc()}
    n = engine.discover_websites(db, providers)
    assert n == 1
    domains = [w.domain for w in db.query(m.TrWebsite).all()]
    assert domains == ["example.com"]
    # the GSC mapping exists only for the kept site
    maps = db.query(m.TrWebsiteProviderMapping).all()
    assert len(maps) == 1 and maps[0].provider == "gsc"
    # properties are still recorded for visibility
    assert db.query(m.TrProviderProperty).filter_by(provider="gsc").count() == 4
    conn = db.query(m.TrProviderConnection).filter_by(provider="gsc").one()
    assert conn.status == "ok"


def test_discovery_ga4_maps_only_existing_websites(db):
    _website(db, "known.com")
    ga4 = StubGsc(props=[PropertyInfo("properties/1", "known.com", "property"),
                         PropertyInfo("properties/2", "stranger.com", "property")])
    providers = {"gsc": StubGsc(), "ga4": ga4, "bing": StubGsc()}
    engine.discover_websites(db, providers)
    maps = db.query(m.TrWebsiteProviderMapping).filter_by(provider="ga4").all()
    assert len(maps) == 1 and maps[0].external_id == "properties/1"
    assert db.query(m.TrWebsite).filter_by(domain="stranger.com").count() == 0


def test_discovery_failure_records_error_without_secret(db, monkeypatch):
    secret = "supersecretkey123"
    monkeypatch.setenv("BING_WEBMASTER_API_KEY", secret)
    providers = {"gsc": StubGsc(), "ga4": StubGsc(),
                 "bing": FailingProvider(ProviderError(f"Bing API auth failed (401) key={secret}", status=401))}
    engine.discover_websites(db, providers)
    conn = db.query(m.TrProviderConnection).filter_by(provider="bing").one()
    assert conn.status == "error"
    assert secret not in (conn.last_error or "")


def test_enqueue_sync_dedupes(db):
    w = _website(db)
    a = engine.enqueue_sync(db, "gsc", w.id, "2026-12-01", "2026-12-03")
    b = engine.enqueue_sync(db, "gsc", w.id, "2026-12-01", "2026-12-03")
    assert a == b
    assert db.query(m.TrSyncJob).count() == 1


def test_run_job_success_writes_rows(db):
    w = _website(db)
    db.add(m.TrWebsiteProviderMapping(website_id=w.id, provider="gsc", external_id="sc-domain:example.com"))
    db.commit()
    gsc = StubGsc(daily=[GscDayRow("2026-12-01", 3, 50, 0.06, 4.2)],
                  dims={"query": [GscDimRow("2026-12-01", 3, 50, 0.06, 4.2, dim="best wellies")]})
    job_id = engine.enqueue_sync(db, "gsc", w.id, "2026-12-01", "2026-12-01")
    engine.process_jobs(db, {"gsc": gsc})
    job = db.query(m.TrSyncJob).get(job_id)
    assert job.status == "done" and job.records_written == 2
    row = db.query(m.TrGscDaily).filter_by(website_id=w.id, date="2026-12-01").one()
    assert row.clicks == 3 and row.position == 4.2
    q = db.query(m.TrGscQuery).filter_by(website_id=w.id).one()
    assert q.query == "best wellies"
    assert db.query(m.TrWebsite).get(w.id).last_synced_at is not None
    # idempotent: re-running replaces, never duplicates
    engine.enqueue_sync(db, "gsc", w.id, "2026-12-02", "2026-12-02")
    job2 = m.TrSyncJob(provider="gsc", website_id=w.id, date_from="2026-12-02", date_to="2026-12-02")
    db.add(job2)
    db.commit()
    engine.run_job(db, {"gsc": gsc}, job2)
    assert db.query(m.TrGscDaily).filter_by(website_id=w.id).count() == 1  # stub returns same date row


def test_run_job_retryable_then_exhausted(db):
    w = _website(db)
    db.add(m.TrWebsiteProviderMapping(website_id=w.id, provider="gsc", external_id="x"))
    db.commit()

    class FlakyGsc(StubGsc):
        def daily_metrics(self, prop, f, t):
            raise ProviderError("google api 429", retryable=True, status=429)

    job_id = engine.enqueue_sync(db, "gsc", w.id, "2026-12-01", "2026-12-01")
    job = db.query(m.TrSyncJob).get(job_id)
    job.max_attempts = 2
    db.commit()
    engine.run_job(db, {"gsc": FlakyGsc()}, job)
    db.refresh(job)
    assert job.status == "queued" and job.next_retry_at is not None and job.attempts == 1
    engine.run_job(db, {"gsc": FlakyGsc()}, job)
    db.refresh(job)
    assert job.status == "failed" and "429" in job.error


def test_run_job_failure_stores_redacted_error(db, monkeypatch):
    secret = "ya29.tokenvalue456"
    monkeypatch.setenv("GOOGLE_REFRESH_TOKEN", secret)
    w = _website(db)
    db.add(m.TrWebsiteProviderMapping(website_id=w.id, provider="gsc", external_id="x"))
    db.commit()

    class BrokenGsc(StubGsc):
        def daily_metrics(self, prop, f, t):
            raise ProviderError(f"token {secret} rejected", retryable=False, status=401)

    job_id = engine.enqueue_sync(db, "gsc", w.id, "2026-12-01", "2026-12-01")
    engine.process_jobs(db, {"gsc": BrokenGsc()})
    job = db.query(m.TrSyncJob).get(job_id)
    assert job.status == "failed"
    assert secret not in job.error
    conn = db.query(m.TrProviderConnection).filter_by(provider="gsc").one()
    assert conn.status == "error" and secret not in (conn.last_error or "")


def test_process_jobs_single_flight(db):
    assert engine._running.locked() is False
    acquired = engine._running.acquire(blocking=False)
    try:
        assert engine.process_jobs(db, {}) == 0  # overlapping tick is a no-op
    finally:
        engine._running.release()


def test_scheduler_daily_enqueue_once(db):
    sched = TrafficScheduler(lambda: db, providers={}, env={
        "TRAFFIC_SYNC_ENABLED": "true", "TRAFFIC_SYNC_DAILY_TIME": "06:30",
        "TRAFFIC_SYNC_TIMEZONE": "UTC"})
    _website(db)

    class FakeDate:
        @staticmethod
        def now(tz):
            from datetime import datetime as _dt
            return _dt(2026, 12, 9, 6, 45, tzinfo=tz)  # after 06:30: must still fire

    import app.traffic.scheduler as sched_mod
    orig = sched_mod.datetime
    sched_mod.datetime = FakeDate
    try:
        sched.tick()
        jobs1 = db.query(m.TrSyncJob).count()
        sched.tick()  # same minute: no duplicate enqueue
        assert db.query(m.TrSyncJob).count() == jobs1
        assert jobs1 == 2  # gsc + ga4 (bing/yandex/cloudflare keys absent)
    finally:
        sched_mod.datetime = orig


# -- review note: 401 per provider is non-retryable and secret-free ----------

def _make_client(status, body, capture):
    def handler(request: httpx.Request) -> httpx.Response:
        capture["url"] = str(request.url)
        return httpx.Response(status, json=body)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_google_401_non_retryable_no_secret(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "cid")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "csecret")
    monkeypatch.setenv("GOOGLE_REFRESH_TOKEN", "rtokensecret")
    google_mod.reset_google_cache()
    capture = {}
    routes_client = _make_client(401, {"error": "unauthorized"}, capture)
    p = google_mod.SearchConsoleProvider(client=routes_client)
    with pytest.raises(ProviderError) as ei:
        p.list_properties()
    assert ei.value.retryable is False
    assert "rtokensecret" not in str(ei.value) and "csecret" not in str(ei.value)


def test_bing_401_non_retryable_no_secret(monkeypatch):
    monkeypatch.setenv("BING_WEBMASTER_API_KEY", "bingsecret999")
    capture = {}
    p = bing_mod.BingWebmasterProvider(client=_make_client(401, {"ErrorCode": 2, "Message": "no"}, capture))
    with pytest.raises(ProviderError) as ei:
        p.list_properties()
    assert ei.value.retryable is False
    assert "bingsecret999" not in str(ei.value)
    assert ei.value.__cause__ is None  # raised from None: the apikey URL never chains


def test_yandex_401_non_retryable_no_secret(monkeypatch):
    monkeypatch.setenv("YANDEX_WEBMASTER_TOKEN", "yasecret777")
    yandex_mod.reset_yandex_cache()
    capture = {}
    p = yandex_mod.YandexWebmasterProvider(client=_make_client(401, {"error_message": "bad"}, capture))
    with pytest.raises(ProviderError) as ei:
        p.list_properties()
    assert ei.value.retryable is False
    assert "yasecret777" not in str(ei.value)


def test_cloudflare_401_non_retryable_no_secret(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ANALYTICS_TOKEN", "cfsecret555")
    capture = {}
    p = cf_mod.CloudflareAnalyticsProvider(client=_make_client(401, {"success": False, "errors": []}, capture))
    with pytest.raises(ProviderError) as ei:
        p.list_properties()
    assert ei.value.retryable is False
    assert "cfsecret555" not in str(ei.value)


def test_ga4_401_non_retryable_no_secret(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "cid")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "csecret2")
    monkeypatch.setenv("GOOGLE_REFRESH_TOKEN", "rtokensecret2")
    google_mod.reset_google_cache()
    capture = {}
    p = google_mod.AnalyticsProvider(client=_make_client(401, {"error": "denied"}, capture))
    with pytest.raises(ProviderError) as ei:
        p.list_properties()
    assert ei.value.retryable is False
    assert "rtokensecret2" not in str(ei.value)


def test_google_token_cache_is_threadsafe(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "cid")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "cs")
    monkeypatch.setenv("GOOGLE_REFRESH_TOKEN", "rt")
    google_mod.reset_google_cache()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"access_token": "ya29.x", "expires_in": 3600})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    threads = [threading.Thread(target=google_mod.google_access_token, args=(client,)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls["n"] >= 1  # at least one exchange; no crash, no corrupt cache
    assert google_mod._cached["token"] == "ya29.x"


# -- review fixes ------------------------------------------------------------

def test_recover_stuck_jobs(db):
    from datetime import datetime as _dt, timedelta as _td

    w = _website(db)
    job = m.TrSyncJob(provider="gsc", website_id=w.id, date_from="2026-12-01", date_to="2026-12-01",
                      status="running", started_at=_dt.utcnow() - _td(minutes=45), attempts=1)
    db.add(job)
    db.commit()
    assert engine.recover_stuck_jobs(db) == 1
    db.refresh(job)
    assert job.status == "queued"
    log = db.query(m.TrSyncLog).filter_by(job_id=job.id, level="warn").one()
    assert "stuck in running" in log.message
    # a fresh running job is left alone
    job2 = m.TrSyncJob(provider="gsc", website_id=w.id, date_from="2026-12-02", date_to="2026-12-02",
                       status="running", started_at=_dt.utcnow(), attempts=1)
    db.add(job2)
    db.commit()
    assert engine.recover_stuck_jobs(db) == 0


def test_process_jobs_recovers_stuck_then_runs(db):
    from datetime import datetime as _dt, timedelta as _td

    w = _website(db)
    db.add(m.TrWebsiteProviderMapping(website_id=w.id, provider="gsc", external_id="sc-domain:example.com"))
    job = m.TrSyncJob(provider="gsc", website_id=w.id, date_from="2026-12-01", date_to="2026-12-01",
                      status="running", started_at=_dt.utcnow() - _td(minutes=60), attempts=1)
    db.add(job)
    db.commit()
    engine.process_jobs(db, {"gsc": StubGsc(daily=[GscDayRow("2026-12-01", 1, 2, 0.5, 5.0)])})
    db.refresh(job)
    assert job.status == "done"


def test_run_job_rolls_back_on_integrity_error(db):
    from sqlalchemy.exc import IntegrityError

    w = _website(db)
    db.add(m.TrWebsiteProviderMapping(website_id=w.id, provider="gsc", external_id="x"))
    db.commit()

    class CorruptGsc(StubGsc):
        def daily_metrics(self, prop, f, t):
            raise IntegrityError("INSERT INTO tr_daily_gsc_metrics", {}, Exception("unique constraint"))

    job_id = engine.enqueue_sync(db, "gsc", w.id, "2026-12-01", "2026-12-01")
    engine.run_job(db, {"gsc": CorruptGsc()}, db.query(m.TrSyncJob).get(job_id))
    job = db.query(m.TrSyncJob).get(job_id)
    assert job.status == "failed" and "unique constraint" in job.error
    # session is usable afterwards
    assert db.query(m.TrWebsite).count() == 1


def test_connection_error_only_after_consecutive_failures(db):
    w = _website(db)
    db.add(m.TrWebsiteProviderMapping(website_id=w.id, provider="gsc", external_id="x"))
    db.commit()

    class FlakyGsc(StubGsc):
        def daily_metrics(self, prop, f, t):
            raise ProviderError("some transient site problem", retryable=False)

    for i in range(2):
        jid = engine.enqueue_sync(db, "gsc", w.id, f"2026-12-0{i+1}", f"2026-12-0{i+1}")
        engine.run_job(db, {"gsc": FlakyGsc()}, db.query(m.TrSyncJob).get(jid))
    conn = db.query(m.TrProviderConnection).filter_by(provider="gsc").first()
    assert conn is None or conn.status != "error"  # one or two bad sites must not kill the connection
    jid = engine.enqueue_sync(db, "gsc", w.id, "2026-12-03", "2026-12-03")
    engine.run_job(db, {"gsc": FlakyGsc()}, db.query(m.TrSyncJob).get(jid))
    conn = db.query(m.TrProviderConnection).filter_by(provider="gsc").one()
    assert conn.status == "error"  # third consecutive failure


def test_connection_error_immediate_on_401(db):
    w = _website(db)
    db.add(m.TrWebsiteProviderMapping(website_id=w.id, provider="gsc", external_id="x"))
    db.commit()

    class UnauthorizedGsc(StubGsc):
        def daily_metrics(self, prop, f, t):
            raise ProviderError("google api auth/permission error (401)", retryable=False, status=401)

    jid = engine.enqueue_sync(db, "gsc", w.id, "2026-12-01", "2026-12-01")
    engine.run_job(db, {"gsc": UnauthorizedGsc()}, db.query(m.TrSyncJob).get(jid))
    conn = db.query(m.TrProviderConnection).filter_by(provider="gsc").one()
    assert conn.status == "error"


def test_enqueue_daily_includes_bing_when_key_set(db, monkeypatch):
    monkeypatch.setenv("BING_WEBMASTER_API_KEY", "k")
    _website(db)
    assert engine.enqueue_daily(db) == 3  # gsc + ga4 + bing
