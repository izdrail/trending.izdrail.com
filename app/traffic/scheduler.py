"""In-process traffic sync scheduler, ported from trafic server/src/sync/scheduler.ts.

Enqueues the daily sync at TRAFFIC_SYNC_DAILY_TIME (default 06:30) in
TRAFFIC_SYNC_TIMEZONE (default Europe/London) and processes due jobs every
30 seconds. Started from the app lifespan when TRAFFIC_SYNC_ENABLED=true;
single-threaded by the engine's process_jobs lock, so overlapping ticks are
harmless."""
from __future__ import annotations

import asyncio
import os
from datetime import datetime
from typing import Callable, Optional
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from app.core.logging import logger
from app.core.redact import redact
from app.traffic import sync as engine
from app.traffic.providers.registry import get_providers

TICK_SECONDS = 30


class TrafficScheduler:
    def __init__(self, session_factory: Callable[[], Session], providers=None,
                 env: Optional[dict] = None):
        self._session_factory = session_factory
        self._providers = providers  # tests inject stubs; None builds from env lazily
        self._env = env if env is not None else dict(os.environ)
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()
        self._last_daily_key = ""

    def _daily_time(self) -> str:
        return self._env.get("TRAFFIC_SYNC_DAILY_TIME", "06:30")

    def _tz(self) -> ZoneInfo:
        try:
            return ZoneInfo(self._env.get("TRAFFIC_SYNC_TIMEZONE", "Europe/London"))
        except Exception:
            return ZoneInfo("UTC")

    def _providers_or_build(self):
        if self._providers is None:
            self._providers = get_providers()
        return self._providers

    def tick(self) -> None:
        """One scheduler pass: enqueue the daily sync when due, then drain jobs."""
        db = self._session_factory()
        try:
            now = datetime.now(self._tz())
            # Fire once per day at or after the daily time (never exact-minute
            # equality: a tick landing a minute late must not skip the day).
            today_key = now.date().isoformat()
            if now.strftime("%H:%M") >= self._daily_time() and self._last_daily_key != today_key:
                self._last_daily_key = today_key
                n = engine.enqueue_daily(db)
                logger.info(f"traffic daily sync enqueued: {n} jobs")
            done = engine.process_jobs(db, self._providers_or_build())
            if done > 0:
                logger.info(f"traffic sync jobs processed: {done}")
        except Exception as e:  # a tick must never kill the loop; no exc_info (secret hygiene)
            logger.error(f"traffic scheduler tick failed: {redact(str(e))}")
        finally:
            db.close()

    async def _loop(self) -> None:
        while not self._stop.is_set():
            await asyncio.to_thread(self.tick)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=TICK_SECONDS)
            except asyncio.TimeoutError:
                pass

    def start(self) -> None:
        if self._env.get("TRAFFIC_SYNC_ENABLED", "false").lower() != "true":
            logger.info("traffic sync scheduler disabled")
            return
        db = self._session_factory()
        try:
            # At process start every "running" job is stale by definition.
            recovered = engine.recover_stuck_jobs(db, max_minutes=0)
            if recovered:
                logger.warning(f"traffic scheduler: reset {recovered} stuck running jobs on start")
        finally:
            db.close()
        self._task = asyncio.create_task(self._loop())
        logger.info(f"traffic sync scheduler started: daily {self._daily_time()} "
                    f"{self._env.get('TRAFFIC_SYNC_TIMEZONE', 'Europe/London')}")

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            try:
                await self._task
            except asyncio.CancelledError:
                pass
