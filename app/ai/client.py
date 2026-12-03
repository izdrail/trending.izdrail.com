"""Ollama client: timeouts, TTL cache, JSON mode. Raises AIUnavailable on any failure (callers fall back)."""
from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Dict, List, Optional

import httpx

from app.ai.config import ai_settings
from app.core.config import settings


class AIUnavailable(Exception):
    pass


_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


def strip_thinking(text: str) -> str:
    """Remove <think> blocks (closed, or an unclosed one running to the end) from a model reply."""
    text = _THINK_RE.sub("", text or "")
    text = re.sub(r"<think>.*\Z", "", text, flags=re.S | re.I)
    return text.replace("</think>", "").strip()


class OllamaClient:
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None, timeout: Optional[float] = None,
                 transport: Optional[httpx.AsyncBaseTransport] = None, cache_ttl: Optional[int] = None,
                 max_cache: int = 256):
        self.base_url = (base_url or ai_settings.base_url).rstrip("/")
        self.model = model or ai_settings.model
        self.timeout = timeout or ai_settings.timeout
        self.cache_ttl = ai_settings.cache_ttl if cache_ttl is None else cache_ttl
        self._transport = transport
        self._cache: Dict[str, tuple] = {}
        self._max_cache = max_cache

    def _key(self, messages: List[dict], json_mode: bool, temperature: float, model: Optional[str] = None) -> str:
        raw = json.dumps([model or self.model, messages, json_mode, temperature], sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _cache_get(self, key: str) -> Optional[str]:
        hit = self._cache.get(key)
        if hit and hit[0] > time.monotonic():
            return hit[1]
        self._cache.pop(key, None)
        return None

    def _cache_put(self, key: str, value: str) -> None:
        if self.cache_ttl <= 0:
            return
        if len(self._cache) >= self._max_cache:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = (time.monotonic() + self.cache_ttl, value)

    async def chat(self, system: str, user: str, json_mode: bool = False, temperature: float = 0.1,
                   num_predict: int = 700, model: Optional[str] = None) -> str:
        if not ai_settings.enabled:
            raise AIUnavailable("AI is disabled (AI_ENABLED=false)")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        key = self._key(messages, json_mode, temperature, model)
        cached = self._cache_get(key)
        if cached is not None:
            return cached
        body: Dict[str, Any] = {
            "model": model or self.model, "messages": messages, "stream": False, "think": False, "keep_alive": ai_settings.keep_alive,
            "options": {"temperature": temperature, "num_predict": num_predict},
        }
        if json_mode:
            body["format"] = "json"
        try:
            async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport,
                                         headers={"User-Agent": settings.HTTP_USER_AGENT}) as c:
                r = await c.post(f"{self.base_url}/api/chat", json=body)
            if r.status_code >= 400:
                raise AIUnavailable(f"Ollama returned HTTP {r.status_code}")
            text = strip_thinking((r.json().get("message") or {}).get("content", ""))
        except httpx.HTTPError as e:
            raise AIUnavailable(f"Ollama request failed: {type(e).__name__}") from e
        except ValueError as e:
            raise AIUnavailable("Ollama returned invalid JSON") from e
        if not text:
            raise AIUnavailable("Ollama returned an empty answer")
        self._cache_put(key, text)
        return text

    async def chat_json(self, system: str, user: str, **kw) -> Any:
        text = await self.chat(system, user, json_mode=True, **kw)
        try:
            return json.loads(text)
        except ValueError as e:
            raise AIUnavailable("model did not return valid JSON") from e


_client: Optional[OllamaClient] = None


def get_client() -> OllamaClient:
    global _client
    if _client is None:
        _client = OllamaClient()
    return _client
