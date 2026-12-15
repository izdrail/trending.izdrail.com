"""Background mirror of active Shorts projects: local status stays fresh while the user is away.

Follows the TrafficScheduler pattern: an asyncio loop started from the lifespan, cheap ticks,
no-op when the Shorts app is not configured. Remote calls run in a thread so the loop never blocks."""
from __future__ import annotations

import asyncio
import os
from typing import Callable, Optional

from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.core.logging import logger
from app.core.redact import redact
from app.db.models import ShortsProjectRow
from app.shorts import service as svc
from app.shorts.client import enabled, get_client

TICK_SECONDS = 15
MAX_ROWS_PER_TICK = 8


class ShortsSync:
    def __init__(self, session_factory: Callable[[], Session], env: Optional[dict] = None):
        self._session_factory = session_factory
        self._env = env if env is not None else dict(os.environ)
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()
        self._last_id = 0

    def tick(self) -> int:
        if not enabled(self._env):
            return 0  # feature flag off: no data access, no remote calls
        client = get_client()
        if not client.configured():
            return 0
        db = self._session_factory()
        try:
            row = ShortsProjectRow
            # Previously completed rows get one initial projection without unbounded dashboard fan-out.
            # Rotate the bounded queue to avoid starving later rows when a peer is unavailable.
            candidates = db.query(row).filter(or_(row.status.in_(svc.ACTIVE),
                (row.status == "done") & (row.mirror_checked_at.is_(None)))).order_by(
                    row.mirror_checked_at, row.id)
            rows = candidates.filter(row.id > self._last_id).order_by(None).order_by(row.id).limit(MAX_ROWS_PER_TICK).all()
            if len(rows) < MAX_ROWS_PER_TICK:
                rows.extend(candidates.filter(row.id <= self._last_id).order_by(None).order_by(row.id)
                            .limit(MAX_ROWS_PER_TICK - len(rows)).all())
            if rows:
                self._last_id = rows[-1].id
            for r in rows:
                if r.remote_project_id:
                    svc.sync_row(db, r, client)
                else:
                    svc.reconcile_creation(db, r, client)
            return len(rows)
        finally:
            db.close()

    async def _run(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.to_thread(self.tick)
            except Exception as exc:  # noqa: BLE001 - a sync failure must never kill the app loop
                logger.warning("shorts sync tick failed: %s", redact(exc))
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=TICK_SECONDS)
            except asyncio.TimeoutError:
                pass

    def start(self) -> None:
        enabled = self._env.get("SHORTS_SYNC_ENABLED", "true").lower() in ("1", "true", "yes")
        if enabled and self._task is None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task
            self._task = None
