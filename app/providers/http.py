"""Shared outbound HTTP client: identified User-Agent, timeouts, retry with backoff, per-host spacing."""
from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Dict, Optional

import httpx

from app.core.config import settings
from app.core.logging import logger
from app.core.redact import redact

RETRY_STATUS = {429, 500, 502, 503, 504}


class HttpError(Exception):
    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class HttpClient:
    def __init__(
        self,
        user_agent: Optional[str] = None,
        timeout: float = 20.0,
        retries: int = 2,
        backoff: float = 1.0,
        min_interval_by_host: Optional[Dict[str, float]] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        sleep=asyncio.sleep,
        proxy: Optional[str] = None,
    ):
        self.user_agent = user_agent or settings.HTTP_USER_AGENT
        self.retries = retries
        self.backoff = backoff
        self.min_interval_by_host = min_interval_by_host or {}
        self._last_call: Dict[str, float] = {}
        self._locks: Dict[str, asyncio.Lock] = {}
        self._sleep = sleep
        self._client = httpx.AsyncClient(
            timeout=timeout,
            headers={"User-Agent": self.user_agent},
            follow_redirects=True,
            transport=transport,
            **({"proxy": proxy} if proxy else {}),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _space(self, host: str) -> None:
        gap = self.min_interval_by_host.get(host)
        if not gap:
            return
        lock = self._locks.setdefault(host, asyncio.Lock())
        async with lock:
            wait = self._last_call.get(host, 0) + gap - time.monotonic()
            if wait > 0:
                await self._sleep(wait)
            self._last_call[host] = time.monotonic()

    async def get(self, url: str, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None) -> httpx.Response:
        host = httpx.URL(url).host
        last: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            await self._space(host)
            try:
                r = await self._client.get(url, params=params, headers=headers)
                if r.status_code in RETRY_STATUS and attempt < self.retries:
                    retry_after = r.headers.get("retry-after")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else self.backoff * (2 ** attempt)
                    logger.warning("GET %s -> %s, retry in %.1fs", redact(url), r.status_code, delay)
                    await self._sleep(delay + random.uniform(0, 0.25))
                    continue
                if r.status_code >= 400:
                    raise HttpError(f"GET {redact(url)} -> {r.status_code}", r.status_code)
                return r
            except httpx.TransportError as e:
                last = e
                if attempt < self.retries:
                    await self._sleep(self.backoff * (2 ** attempt))
                    continue
        raise HttpError(f"GET {redact(url)} failed: {redact(last)}")

    async def get_json(self, url: str, **kw) -> Any:
        return (await self.get(url, **kw)).json()

    async def get_text(self, url: str, **kw) -> str:
        return (await self.get(url, **kw)).text
