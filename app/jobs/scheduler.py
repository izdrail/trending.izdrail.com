"""In-process collection scheduler (same pattern as Trafic): provider-specific intervals,
failure backoff, one run per provider at a time, every run recorded in provider_runs."""
from __future__ import annotations

import asyncio
import os
import time
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.categories import CATEGORIES  # noqa: F401  (re-exported for providers)
from app.core.logging import logger
from app.db.models import ProviderRun
from app.db.repository import save_result
from app.providers.base import CollectContext, Provider, ProviderStatus
from app.providers.http import HttpClient
from app.core.redact import redact
from app.providers.registry import all_providers, get_provider, provider_status

MAX_BACKOFF_FACTOR = 8


class Scheduler:
    def __init__(self, session_factory: Callable[[], Session], http_factory: Callable[[], HttpClient] = HttpClient,
                 env: Optional[Dict[str, str]] = None, max_parallel: int = 4,
                 geos: Optional[List[str]] = None):
        self._session_factory = session_factory
        self._http_factory = http_factory
        self._env = env if env is not None else dict(os.environ)
        self._locks: Dict[str, asyncio.Lock] = {}
        self._sem = asyncio.Semaphore(max_parallel)
        self._geos = geos or [g for g in self._env.get("COLLECT_GEOS", "US,GB").split(",") if g]
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()
        self._last_prune: Optional[datetime] = None
        self._last_insights_day = None

    # ---- state helpers -------------------------------------------------
    def _recent_runs(self, db: Session, name: str, limit: int = 12) -> List[ProviderRun]:
        return (db.query(ProviderRun).filter(ProviderRun.provider == name)
                .order_by(ProviderRun.started_at.desc()).limit(limit).all())

    def consecutive_failures(self, db: Session, name: str) -> int:
        n = 0
        for r in self._recent_runs(db, name):
            if r.status == "failed":
                n += 1
            elif r.status == "ok":
                break
        return n

    def is_due(self, db: Session, p: Provider, now: datetime) -> bool:
        runs = self._recent_runs(db, p.name, 1)
        if not runs:
            return True
        last = runs[0]
        if last.status == "running":
            return False
        factor = min(2 ** self.consecutive_failures(db, p.name), MAX_BACKOFF_FACTOR)
        return now >= last.started_at + timedelta(minutes=p.default_interval_minutes * factor)

    def recover_stale_runs(self) -> int:
        db = self._session_factory()
        try:
            rows = db.query(ProviderRun).filter(ProviderRun.status == "running").all()
            for r in rows:
                r.status, r.error, r.finished_at = "failed", "interrupted by restart", datetime.utcnow()
            db.commit()
            return len(rows)
        finally:
            db.close()

    # ---- running -------------------------------------------------------
    async def run_provider(self, name: str) -> Optional[ProviderRun]:
        p = get_provider(name)
        if p is None:
            raise KeyError(name)
        if provider_status(p, self._env) != ProviderStatus.AVAILABLE:
            return None
        lock = self._locks.setdefault(name, asyncio.Lock())
        if lock.locked():
            return None
        async with lock, self._sem:
            db = self._session_factory()
            http = self._http_factory()
            started = datetime.utcnow()
            run = ProviderRun(provider=name, started_at=started, status="running", items=0)
            db.add(run)
            db.commit()
            t0 = time.monotonic()
            try:
                from app.services.tracking import tracked_keywords
                kws = tracked_keywords(db, self._env)
                result = await p.collect(CollectContext(http=http, geos=self._geos, keywords=kws, env=self._env))
                counts = save_result(db, result)
                if name.startswith("instagram_audio"):
                    from app.services.instagram_audio import sync_audio
                    sync_audio(db)
                if name == "instagram_hashtag":
                    from app.services.instagram_media import sync_media
                    sync_media(db)
                run.status, run.items = "ok", sum(counts.values())
                logger.info("provider %s ok: %s", name, counts)
            except Exception as e:  # recorded, never crashes the loop
                db.rollback()
                run.status, run.error = "failed", redact(f"{type(e).__name__}: {e}")[:1000]
                logger.warning("provider %s failed: %s", name, run.error)
            finally:
                run.finished_at = datetime.utcnow()
                run.duration_ms = int((time.monotonic() - t0) * 1000)
                db.add(run)
                db.commit()
                db.refresh(run)
                db.expunge(run)
                db.close()
                await http.aclose()
            return run

    async def tick(self, now: Optional[datetime] = None) -> List[str]:
        now = now or datetime.utcnow()
        due: List[str] = []
        db = self._session_factory()
        try:
            for p in all_providers():
                if provider_status(p, self._env) == ProviderStatus.AVAILABLE and self.is_due(db, p, now):
                    due.append(p.name)
        finally:
            db.close()
        await asyncio.gather(*(self.run_provider(n) for n in due))
        if due:
            self.maintenance(now)
        await self.maybe_daily_insights(now)
        if self._last_prune is None or now - self._last_prune >= timedelta(hours=12):
            self._last_prune = now
            self.prune(now)
        return due

    def prune(self, now: Optional[datetime] = None) -> None:
        from app.services.retention import prune
        db = self._session_factory()
        try:
            prune(db, now)
        except Exception:
            logger.exception("retention failed")
        finally:
            db.close()

    def maintenance(self, now: Optional[datetime] = None) -> None:
        """Roll signals into hour/day snapshots after new data arrived (idempotent)."""
        from app.services.rollup import rollup_recent
        db = self._session_factory()
        try:
            rollup_recent(db, now)
            from app.services.topics import backfill_categories
            backfill_categories(db)
            from app.services.watchlist import detect_spikes
            detect_spikes(db, now)
        except Exception:
            logger.exception("rollup/categorise failed")
        finally:
            db.close()

    async def maybe_daily_insights(self, now: Optional[datetime] = None) -> bool:
        """Once per day (after AI_DAILY_INSIGHTS_HOUR UTC, default 6): generate the daily briefing and
        pre-warm explanations for the fastest risers on local Ollama. Cached in ai_insights; failures are
        recorded there as deterministic fallbacks, never raised."""
        now = now or datetime.utcnow()
        if self._env.get("AI_DAILY_INSIGHTS_ENABLED", "true").strip().lower() in ("0", "false", "no", "off"):
            return False
        try:
            hour = int(self._env.get("AI_DAILY_INSIGHTS_HOUR", "6"))
        except ValueError:
            hour = 6
        if now.hour < hour or self._last_insights_day == now.date():
            return False
        self._last_insights_day = now.date()
        from app.ai import briefing
        db = self._session_factory()
        try:
            await briefing.generate_daily(db, now=now)
            await briefing.prewarm_analyses(db, n=5)
        except Exception:
            logger.exception("daily insights failed")
        finally:
            db.close()
        return True

    # ---- loop ----------------------------------------------------------
    async def _loop(self, tick_seconds: int) -> None:
        while not self._stop.is_set():
            try:
                await self.tick()
            except Exception:
                logger.exception("scheduler tick failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=tick_seconds)
            except asyncio.TimeoutError:
                pass

    def start(self, tick_seconds: int = 30) -> None:
        self.recover_stale_runs()
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(tick_seconds))

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            await self._task
            self._task = None
