"""Bing Webmaster Tools API adapter, ported from trafic server/src/providers/bing.ts.

Endpoint shape: https://ssl.bing.com/webmaster/api.svc/json/<Method>?siteUrl=...&apikey=...
JSON responses wrap the payload in {"d": [...]}. GetQueryStats/GetPageStats/
GetRankAndTrafficStats take no date range; they return a trailing window
(~3 months) of daily rows, so we fetch once and filter client-side."""
from __future__ import annotations

import datetime as _dt
import os
import re
from typing import Any, Dict, List, Optional

import httpx

from app.core.redact import redact
from app.traffic.providers.base import (
    BingDayRow, BingPageRow, BingQueryRow, HealthResult, PropertyInfo,
    ProviderError, days_between,
)

BASE = "https://ssl.bing.com/webmaster/api.svc/json"

# Historical import depth: the stats endpoints only return a trailing window,
# so clamp lookback to ~90 days regardless of SYNC_LOOKBACK_DAYS.
BING_MAX_LOOKBACK_DAYS = 90


def bing_effective_from(from_d: str, to_d: str) -> str:
    if days_between(from_d, to_d) > BING_MAX_LOOKBACK_DAYS:
        earliest = _dt.date.fromisoformat(to_d) - _dt.timedelta(days=BING_MAX_LOOKBACK_DAYS)
        return earliest.isoformat()
    return from_d


def _bing_date(v: Optional[str]) -> Optional[str]:
    """Bing dates arrive as "2011-09-16T00:00:00-07:00" or "/Date(...)"; normalise to YYYY-MM-DD."""
    if not v:
        return None
    m = re.match(r"^(\d{4}-\d{2}-\d{2})", v)
    if m:
        return m.group(1)
    ms = re.search(r"/Date\((\d+)(?:[+-]\d{4})?\)/", v)
    if ms:
        return _dt.datetime.fromtimestamp(int(ms.group(1)) / 1000, _dt.timezone.utc).date().isoformat()
    return None


def _in_range(date: Optional[str], from_d: str, to_d: str) -> bool:
    return bool(date) and from_d <= date <= to_d


def _call(client: httpx.Client, method: str, params: Dict[str, str]) -> Any:
    key = os.environ.get("BING_WEBMASTER_API_KEY")
    if not key:
        raise ProviderError("Bing Webmaster API key not configured", retryable=False)
    try:
        res = client.get(f"{BASE}/{method}", params={**params, "apikey": key}, timeout=30.0)
    except httpx.HTTPError as e:
        raise ProviderError("Bing API network error", retryable=True) from None
    if res.status_code in (401, 403):
        raise ProviderError(f"Bing API auth failed ({res.status_code}) - check the API key",
                            retryable=False, status=res.status_code)
    if res.status_code == 429 or res.status_code >= 500:
        raise ProviderError(f"Bing API throttled/unavailable ({res.status_code})",
                            retryable=True, status=res.status_code)
    if res.status_code != 200:
        # A fresh key can 404 until it propagates; treat 404 as retryable.
        raise ProviderError(f"Bing API error {res.status_code}",
                            retryable=res.status_code == 404, status=res.status_code)
    body = res.json()
    # Error responses arrive as {"ErrorCode":N,"Message":...} with no d wrapper.
    if body.get("ErrorCode"):
        # 1 = internal (retryable); 2 = invalid key/not authorised; 3 = invalid parameters.
        raise ProviderError(f"Bing API error {body['ErrorCode']}: {body.get('Message', 'unknown')}",
                            retryable=body["ErrorCode"] == 1)
    if "d" not in body:
        raise ProviderError("Bing API: unexpected response shape", retryable=True)
    return body["d"]


class BingWebmasterProvider:
    name = "bing"

    def __init__(self, client: Optional[httpx.Client] = None):
        self._client = client or httpx.Client()

    def health(self) -> HealthResult:
        if not os.environ.get("BING_WEBMASTER_API_KEY"):
            return HealthResult(False, "unconfigured", "BING_WEBMASTER_API_KEY not set")
        try:
            sites = self.list_properties()
            return HealthResult(True, "ok", f"{len(sites)} sites on account")
        except Exception as e:
            msg = redact(str(e))
            status = "error" if isinstance(e, ProviderError) and e.status == 401 else "unavailable"
            return HealthResult(False, status, msg)

    def list_properties(self) -> List[PropertyInfo]:
        rows = _call(self._client, "GetUserSites", {})
        out = []
        for s in rows:
            url = s.get("Url")
            if not url:
                continue
            host = re.sub(r"^https?://", "", str(url)).split("/")[0]
            out.append(PropertyInfo(external_id=str(url), display_name=host, property_type="site"))
        return out

    def daily_metrics(self, site_url: str, from_d: str, to_d: str) -> List[BingDayRow]:
        rows = _call(self._client, "GetRankAndTrafficStats", {"siteUrl": site_url})
        return [BingDayRow(d, r.get("Clicks") or 0, r.get("Impressions") or 0)
                for r in rows if (d := _bing_date(r.get("Date"))) and _in_range(d, from_d, to_d)]

    def query_stats(self, site_url: str, from_d: str, to_d: str) -> List[BingQueryRow]:
        rows = _call(self._client, "GetQueryStats", {"siteUrl": site_url})
        return [BingQueryRow(d, r.get("Clicks") or 0, r.get("Impressions") or 0,
                             query=str(r.get("Query") or ""),
                             avg_click_position=r.get("AvgClickPosition"),
                             avg_impression_position=r.get("AvgImpressionPosition"))
                for r in rows
                if (d := _bing_date(r.get("Date"))) and _in_range(d, from_d, to_d) and r.get("Query")]

    def page_stats(self, site_url: str, from_d: str, to_d: str) -> List[BingPageRow]:
        rows = _call(self._client, "GetPageStats", {"siteUrl": site_url})
        return [BingPageRow(d, r.get("Clicks") or 0, r.get("Impressions") or 0,
                            page=str(r.get("Query") or ""),
                            avg_click_position=r.get("AvgClickPosition"),
                            avg_impression_position=r.get("AvgImpressionPosition"))
                for r in rows
                if (d := _bing_date(r.get("Date"))) and _in_range(d, from_d, to_d) and r.get("Query")]
