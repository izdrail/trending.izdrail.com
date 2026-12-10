"""Sync engine, ported from trafic server/src/sync/engine.ts.

Pulls provider data into durable snapshots. Idempotent by construction:
every write goes through upsert_row keyed on (website, date, dimension...,
source), so re-running a range replaces rows instead of duplicating them.

A failing provider never blocks the others; a provider whose credentials are
absent is recorded 'unconfigured'/'unavailable' in tr_provider_connections
and its jobs fail fast as non-retryable. Errors stored on jobs/connections
are scrubbed through core redact - provider exception text must never carry
a token, and Bing adapters raise `from None` so the apikey URL never chains."""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from app.core.logging import logger
from app.core.redact import redact
from app.traffic import models as m
from app.traffic.providers.base import NoMappingError, ProviderError, add_days, today
from app.traffic.providers.bing import BING_MAX_LOOKBACK_DAYS  # noqa: F401 (documented clamp)
from app.traffic.providers.yandex import yandex_effective_from
from app.traffic.upsert import upsert_row


def slog(db: Session, job_id: Optional[int], provider: str, website_id: Optional[int],
         level: str, message: str) -> None:
    db.add(m.TrSyncLog(job_id=job_id, provider=provider, website_id=website_id,
                       level=level, message=redact(message)))
    db.commit()


def set_connection_status(db: Session, provider: str, status: str,
                          detail: Optional[str] = None, error: Optional[str] = None) -> None:
    row = db.query(m.TrProviderConnection).filter_by(provider=provider).first()
    if row is None:
        row = m.TrProviderConnection(provider=provider)
        db.add(row)
    row.status = status
    row.last_check_at = datetime.utcnow()
    row.last_error = redact(error) if error else None
    row.detail = redact(detail) if detail else None
    db.commit()


# ---------- Website discovery ----------

def _upsert_website(db: Session, domain: str, display_name: str) -> Optional[int]:
    """Register a website unless it is excluded; returns its id or None."""
    domain = domain.lower()
    if m.is_excluded_domain(domain):
        logger.info(f"traffic discovery: skipping excluded domain {domain}")
        return None
    existing = db.query(m.TrWebsite).filter_by(domain=domain).first()
    if existing:
        return existing.id
    w = m.TrWebsite(domain=domain, display_name=display_name, first_discovered_at=datetime.utcnow())
    db.add(w)
    db.commit()
    return w.id


def _upsert_mapping(db: Session, website_id: int, provider: str, external_id: str) -> None:
    upsert_row(db, m.TrWebsiteProviderMapping,
               {"website_id": website_id, "provider": provider}, {"external_id": external_id})
    db.commit()


def mapping_for(db: Session, website_id: int, provider: str) -> Optional[str]:
    row = db.query(m.TrWebsiteProviderMapping).filter_by(website_id=website_id, provider=provider).first()
    return row.external_id if row else None


def _record_properties(db: Session, provider: str, props) -> None:
    for p in props:
        upsert_row(db, m.TrProviderProperty, {"provider": provider, "external_id": p.external_id},
                   {"display_name": p.display_name, "property_type": p.property_type})
    db.commit()


def discover_websites(db: Session, providers: Dict[str, Any]) -> int:
    """Discover provider properties and register websites.

    GSC properties create websites (minus excluded domains); ga4/bing/yandex/
    cloudflare map onto existing websites by exact domain only - they never
    create websites. Returns the number of websites registered/updated."""
    count = 0

    # GSC: one website per property.
    try:
        props = providers["gsc"].list_properties()
        _record_properties(db, "gsc", props)
        for p in props:
            wid = _upsert_website(db, p.display_name.lower(), p.display_name)
            if wid is not None:
                _upsert_mapping(db, wid, "gsc", p.external_id)
                count += 1
        set_connection_status(db, "gsc", "ok", f"{len(props)} properties discovered")
    except Exception as e:
        set_connection_status(db, "gsc", "error", error=str(e))
        logger.warning(f"gsc discovery failed: {redact(str(e))}")

    # GA4: automatic mapping only when the display name matches a known
    # website domain; everything else waits for the manual mapping UI.
    try:
        props = providers["ga4"].list_properties()
        _record_properties(db, "ga4", props)
        for p in props:
            existing = db.query(m.TrWebsite).filter(m.TrWebsite.domain == p.display_name.lower()).first()
            if existing:
                _upsert_mapping(db, existing.id, "ga4", p.external_id)
        set_connection_status(db, "ga4", "ok", f"{len(props)} properties discovered")
    except Exception as e:
        set_connection_status(db, "ga4", "error", error=str(e))
        logger.warning(f"ga4 discovery failed: {redact(str(e))}")

    # Bing: map by host only.
    try:
        props = providers["bing"].list_properties()
        _record_properties(db, "bing", props)
        for p in props:
            existing = db.query(m.TrWebsite).filter(m.TrWebsite.domain == p.display_name.lower()).first()
            if existing:
                _upsert_mapping(db, existing.id, "bing", p.external_id)
        set_connection_status(db, "bing", "ok", f"{len(props)} sites discovered")
    except Exception as e:
        set_connection_status(db, "bing", "error", error=str(e))
        logger.warning(f"bing discovery failed: {redact(str(e))}")

    # Yandex: map by exact domain only (never creates websites).
    if os.environ.get("YANDEX_WEBMASTER_TOKEN"):
        try:
            props = providers["yandex"].list_properties()
            _record_properties(db, "yandex", props)
            mapped = 0
            for p in props:
                existing = db.query(m.TrWebsite).filter(m.TrWebsite.domain == p.display_name.lower()).first()
                if existing:
                    _upsert_mapping(db, existing.id, "yandex", p.external_id)
                    mapped += 1
            set_connection_status(db, "yandex", "ok", f"{len(props)} hosts discovered, {mapped} mapped")
        except Exception as e:
            set_connection_status(db, "yandex", "error", error=str(e))
            logger.warning(f"yandex discovery failed: {redact(str(e))}")

    # Cloudflare: map by exact domain only (never creates websites).
    if os.environ.get("CLOUDFLARE_ANALYTICS_TOKEN"):
        try:
            props = providers["cloudflare"].list_properties()
            _record_properties(db, "cloudflare", props)
            mapped = 0
            for p in props:
                existing = db.query(m.TrWebsite).filter(m.TrWebsite.domain == p.display_name.lower()).first()
                if existing:
                    _upsert_mapping(db, existing.id, "cloudflare", p.external_id)
                    mapped += 1
            set_connection_status(db, "cloudflare", "ok", f"{len(props)} zones discovered, {mapped} mapped")
        except Exception as e:
            set_connection_status(db, "cloudflare", "error", error=str(e))
            logger.warning(f"cloudflare discovery failed: {redact(str(e))}")

    return count


# ---------- Job queue ----------

def enqueue_sync(db: Session, provider: str, website_id: Optional[int], from_d: str, to_d: str) -> int:
    """Enqueue one sync job; an equivalent queued/running job is reused."""
    dup = (db.query(m.TrSyncJob)
           .filter(m.TrSyncJob.provider == provider,
                   m.TrSyncJob.website_id.is_(website_id) if website_id is None
                   else m.TrSyncJob.website_id == website_id,
                   m.TrSyncJob.date_from == from_d, m.TrSyncJob.date_to == to_d,
                   m.TrSyncJob.status.in_(("queued", "running")))
           .first())
    if dup:
        return dup.id
    job = m.TrSyncJob(provider=provider, website_id=website_id, date_from=from_d, date_to=to_d)
    db.add(job)
    db.commit()
    return job.id


def enqueue_daily(db: Session) -> int:
    """Daily incremental syncs (last 3 days to catch GSC finalisation)."""
    sites = db.query(m.TrWebsite).filter(m.TrWebsite.active == 1, m.TrWebsite.sync_enabled == 1).all()
    to_d = add_days(today(), -1)
    from_d = add_days(to_d, -2)
    n = 0
    names = ["gsc", "ga4"]
    if os.environ.get("BING_WEBMASTER_API_KEY"):
        names.append("bing")
    if os.environ.get("YANDEX_WEBMASTER_TOKEN"):
        names.append("yandex")
    if os.environ.get("CLOUDFLARE_ANALYTICS_TOKEN"):
        names.append("cloudflare")
    for s in sites:
        for name in names:
            enqueue_sync(db, name, s.id, from_d, to_d)
            n += 1
    return n


def enqueue_historical(db: Session, website_id: int, lookback_days: Optional[int] = None) -> None:
    """Initial historical import for one website across all providers."""
    days = lookback_days if lookback_days is not None else int(os.environ.get("TRAFFIC_SYNC_LOOKBACK_DAYS", "365"))
    to_d = add_days(today(), -1)
    from_d = add_days(to_d, -days)
    enqueue_sync(db, "gsc", website_id, from_d, to_d)
    enqueue_sync(db, "ga4", website_id, from_d, to_d)
    # Bing stats endpoints return a trailing ~90d window regardless of range.
    enqueue_sync(db, "bing", website_id, from_d, to_d)
    if os.environ.get("YANDEX_WEBMASTER_TOKEN"):
        enqueue_sync(db, "yandex", website_id, from_d, to_d)
    if os.environ.get("CLOUDFLARE_ANALYTICS_TOKEN"):
        enqueue_sync(db, "cloudflare", website_id, from_d, to_d)


def backoff_minutes(attempt: int) -> int:
    return min(120, 2 ** attempt)


STUCK_RUNNING_MINUTES = 30

CONSECUTIVE_FAILURES_FOR_ERROR = 3


def recover_stuck_jobs(db: Session, max_minutes: int = STUCK_RUNNING_MINUTES) -> int:
    """Reset jobs stuck in 'running' (dead worker, killed tick) back to queued.

    Called on scheduler start and at the top of every process_jobs pass."""
    cutoff = datetime.utcnow() - timedelta(minutes=max_minutes)
    stuck = (db.query(m.TrSyncJob)
             .filter(m.TrSyncJob.status == "running",
                     m.TrSyncJob.started_at.isnot(None),
                     m.TrSyncJob.started_at < cutoff)
             .all())
    for job in stuck:
        job.status = "queued"
        db.commit()
        slog(db, job.id, job.provider, job.website_id, "warn",
             f"job was stuck in running since {job.started_at.isoformat()}; reset to queued")
    return len(stuck)


def _consecutive_failed_jobs(db: Session, provider: str) -> int:
    n = 0
    for j in (db.query(m.TrSyncJob).filter(m.TrSyncJob.provider == provider)
              .order_by(m.TrSyncJob.id.desc()).limit(20)):
        if j.status == "failed":
            n += 1
        else:
            break
    return n


_running = threading.Lock()


def process_jobs(db: Session, providers: Dict[str, Any]) -> int:
    """Process due jobs one at a time. Call repeatedly (scheduler ticks)."""
    if not _running.acquire(blocking=False):
        return 0
    processed = 0
    try:
        recover_stuck_jobs(db)
        while True:
            job = (db.query(m.TrSyncJob)
                   .filter(m.TrSyncJob.status == "queued",
                           (m.TrSyncJob.next_retry_at.is_(None)) | (m.TrSyncJob.next_retry_at <= datetime.utcnow()))
                   .order_by(m.TrSyncJob.queued_at)
                   .first())
            if not job:
                break
            run_job(db, providers, job)
            processed += 1
    finally:
        _running.release()
    return processed


def run_job(db: Session, providers: Dict[str, Any], job: m.TrSyncJob) -> None:
    job_id = job.id
    provider = job.provider
    website_id = job.website_id
    from_d, to_d = job.date_from, job.date_to
    job.status = "running"
    job.started_at = datetime.utcnow()
    job.attempts += 1
    db.commit()
    slog(db, job.id, provider, website_id, "info", f"sync started {from_d}..{to_d}")
    try:
        if provider == "gsc" and website_id:
            read, written = _sync_gsc(db, providers, website_id, from_d, to_d)
        elif provider == "ga4" and website_id:
            read, written = _sync_ga4(db, providers, website_id, from_d, to_d)
        elif provider == "bing" and website_id:
            read, written = _sync_bing(db, providers, website_id, from_d, to_d)
        elif provider == "yandex" and website_id:
            read, written = _sync_yandex(db, providers, website_id, from_d, to_d)
        elif provider == "cloudflare" and website_id:
            read, written = _sync_cloudflare(db, providers, website_id, from_d, to_d)
        else:
            raise ProviderError(f"unknown job shape: {provider}", retryable=False)
        job.status = "done"
        job.finished_at = datetime.utcnow()
        job.records_read = read
        job.records_written = written
        if website_id:
            w = db.query(m.TrWebsite).get(website_id)
            if w:
                w.last_synced_at = datetime.utcnow()
        db.commit()
        set_connection_status(db, provider, "ok", f"last sync {from_d}..{to_d}: {written} rows")
        slog(db, job.id, provider, website_id, "info", f"sync done: {written} rows written")
    except Exception as e:
        # The session may hold a failed flush; roll back before touching it,
        # then re-read the job rather than trusting the stale instance.
        db.rollback()
        msg = redact(str(e))
        perr = e if isinstance(e, ProviderError) else ProviderError(msg, retryable=False)
        job = db.query(m.TrSyncJob).get(job_id)
        if isinstance(perr, NoMappingError):
            job.status = "skipped"
            job.finished_at = datetime.utcnow()
            job.error = msg
            db.commit()
            slog(db, job_id, provider, website_id, "info", f"sync skipped: {msg}")
            return
        if perr.retryable and job.attempts < job.max_attempts:
            mins = backoff_minutes(job.attempts)
            job.status = "queued"
            job.error = msg
            job.next_retry_at = datetime.utcnow() + timedelta(minutes=mins)
            db.commit()
            slog(db, job_id, provider, website_id, "warn", f"retryable error ({msg}); retry in {mins}m")
        else:
            job.status = "failed"
            job.finished_at = datetime.utcnow()
            job.error = msg
            db.commit()
            # A single bad site must not mark the whole connection broken:
            # connection goes to error after N consecutive failed jobs, or
            # immediately on a non-retryable 401/403 (credentials are wrong).
            if (isinstance(e, ProviderError) and not e.retryable and e.status in (401, 403)) or                     _consecutive_failed_jobs(db, provider) >= CONSECUTIVE_FAILURES_FOR_ERROR:
                set_connection_status(db, provider, "error", error=msg)
            slog(db, job_id, provider, website_id, "error", f"sync failed: {msg}")


# ---------- Per-provider upserts ----------

def _sync_gsc(db: Session, providers, website_id: int, from_d: str, to_d: str):
    prop = mapping_for(db, website_id, "gsc")
    if not prop:
        raise NoMappingError("no GSC property mapped")
    source = "gsc"
    read = written = 0

    daily = providers["gsc"].daily_metrics(prop, from_d, to_d)
    read += len(daily)
    for r in daily:
        upsert_row(db, m.TrGscDaily, {"website_id": website_id, "date": r.date, "source": source},
                   {"clicks": r.clicks, "impressions": r.impressions, "ctr": r.ctr, "position": r.position})
        written += 1

    for dim, model, col in (("query", m.TrGscQuery, "query"), ("page", m.TrGscPage, "page"),
                            ("country", m.TrGscCountry, "country"), ("device", m.TrGscDevice, "device")):
        rows = providers["gsc"].dimension_rows(prop, dim, from_d, to_d)
        read += len(rows)
        for r in rows:
            values = {"clicks": r.clicks, "impressions": r.impressions}
            if col in ("query", "page"):
                values.update({"ctr": r.ctr, "position": r.position})
            upsert_row(db, model, {"website_id": website_id, "date": r.date, col: r.dim, "source": source}, values)
            written += 1
    db.commit()
    return read, written


def _sync_ga4(db: Session, providers, website_id: int, from_d: str, to_d: str):
    prop = mapping_for(db, website_id, "ga4")
    if not prop:
        raise NoMappingError("no GA4 property mapped")
    source = "ga4"
    read = written = 0

    daily = providers["ga4"].daily_metrics(prop, from_d, to_d)
    read += len(daily)
    for r in daily:
        upsert_row(db, m.TrGa4Daily, {"website_id": website_id, "date": r.date, "source": source},
                   {"sessions": r.sessions, "total_users": r.total_users, "active_users": r.active_users,
                    "new_users": r.new_users, "views": r.views, "engaged_sessions": r.engaged_sessions,
                    "engagement_rate": r.engagement_rate, "avg_engagement_time": r.avg_engagement_time,
                    "bounce_rate": r.bounce_rate, "organic_sessions": r.organic_sessions})
        written += 1

    for r in providers["ga4"].channels(prop, from_d, to_d):
        read += 1
        upsert_row(db, m.TrGa4Channel, {"website_id": website_id, "date": r.date,
                                        "channel_group": r.channel_group, "source": source},
                   {"sessions": r.sessions, "users": r.users, "engaged_sessions": r.engaged_sessions})
        written += 1

    for r in providers["ga4"].pages(prop, from_d, to_d):
        read += 1
        upsert_row(db, m.TrGa4Page, {"website_id": website_id, "date": r.date,
                                     "page_path": r.page_path, "source": source},
                   {"views": r.views, "sessions": r.sessions, "users": r.users,
                    "engagement_rate": r.engagement_rate})
        written += 1

    for r in providers["ga4"].countries(prop, from_d, to_d):
        read += 1
        upsert_row(db, m.TrGa4Country, {"website_id": website_id, "date": r.date,
                                        "country": r.country, "source": source},
                   {"sessions": r.sessions, "users": r.users})
        written += 1

    for r in providers["ga4"].devices(prop, from_d, to_d):
        read += 1
        upsert_row(db, m.TrGa4Device, {"website_id": website_id, "date": r.date, "device": r.device,
                                       "browser": r.browser, "os": r.os, "source": source},
                   {"sessions": r.sessions, "users": r.users})
        written += 1
    db.commit()
    return read, written


def _sync_bing(db: Session, providers, website_id: int, from_d: str, to_d: str):
    site_url = mapping_for(db, website_id, "bing")
    if not site_url:
        raise NoMappingError("no Bing site mapped")
    source = "bing"
    read = written = 0

    daily = providers["bing"].daily_metrics(site_url, from_d, to_d)
    read += len(daily)
    for r in daily:
        upsert_row(db, m.TrBingDaily, {"website_id": website_id, "date": r.date, "source": source},
                   {"clicks": r.clicks, "impressions": r.impressions})
        written += 1

    for r in providers["bing"].query_stats(site_url, from_d, to_d):
        read += 1
        upsert_row(db, m.TrBingQuery, {"website_id": website_id, "date": r.date, "query": r.query, "source": source},
                   {"clicks": r.clicks, "impressions": r.impressions,
                    "avg_click_position": r.avg_click_position,
                    "avg_impression_position": r.avg_impression_position})
        written += 1

    for r in providers["bing"].page_stats(site_url, from_d, to_d):
        read += 1
        upsert_row(db, m.TrBingPage, {"website_id": website_id, "date": r.date, "page": r.page, "source": source},
                   {"clicks": r.clicks, "impressions": r.impressions,
                    "avg_click_position": r.avg_click_position,
                    "avg_impression_position": r.avg_impression_position})
        written += 1
    db.commit()
    return read, written


def _sync_yandex(db: Session, providers, website_id: int, from_d: str, to_d: str):
    host_id = mapping_for(db, website_id, "yandex")
    if not host_id:
        raise NoMappingError("no Yandex host mapped")
    source = "yandex"
    read = written = 0
    f = yandex_effective_from(from_d, to_d)

    daily = providers["yandex"].daily_metrics(host_id, f, to_d)
    read += len(daily)
    for r in daily:
        upsert_row(db, m.TrYandexDaily, {"website_id": website_id, "date": r.date, "source": source},
                   {"clicks": r.clicks, "impressions": r.impressions, "position": r.position})
        written += 1

    for r in providers["yandex"].query_stats(host_id, f, to_d):
        read += 1
        upsert_row(db, m.TrYandexQuery, {"website_id": website_id, "date": r.date, "query": r.query, "source": source},
                   {"clicks": r.clicks, "impressions": r.impressions,
                    "avg_show_position": r.avg_show_position,
                    "avg_click_position": r.avg_click_position})
        written += 1

    summary = providers["yandex"].summary(host_id)
    if summary:
        upsert_row(db, m.TrYandexHostSummary, {"website_id": website_id},
                   {"sqi": summary.sqi, "searchable_pages": summary.searchable_pages,
                    "excluded_pages": summary.excluded_pages,
                    "problems_json": json.dumps(summary.problems),
                    "fetched_at": datetime.utcnow()})
        written += 1
    db.commit()
    return read, written


def _sync_cloudflare(db: Session, providers, website_id: int, from_d: str, to_d: str):
    zone_id = mapping_for(db, website_id, "cloudflare")
    if not zone_id:
        raise NoMappingError("no Cloudflare zone mapped")
    source = "cloudflare"

    # The provider clamps the range to each dataset's retention and returns
    # None for fields a dataset could not serve; rows outside retention are
    # simply absent.
    daily = providers["cloudflare"].daily_metrics(zone_id, from_d, to_d)
    read = len(daily)
    written = 0
    for r in daily:
        upsert_row(db, m.TrCloudflareDaily, {"website_id": website_id, "date": r.date, "source": source},
                   {"requests": r.requests, "visits": r.visits, "page_views": r.page_views,
                    "bytes": r.bytes, "cached_requests": r.cached_requests,
                    "cached_bytes": r.cached_bytes, "threats": r.threats,
                    "sample_interval": r.sample_interval})
        written += 1
    db.commit()
    return read, written
