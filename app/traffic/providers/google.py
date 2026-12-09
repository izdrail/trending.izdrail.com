"""Google Search Console + GA4 (Data v1beta / Admin v1beta) adapters.

Ported from trafic server/src/providers/google/*.ts. OAuth2 refresh-token
exchange with an in-memory access-token cache; tokens are never logged.
GSC retention is ~16 months with ~2 day lag; GA4 quotas are token-based per
property so reports are batched by date range with paging."""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import httpx

from app.core.redact import redact
from app.traffic.providers.base import (
    Ga4ChannelRow, Ga4CountryRow, Ga4DayRow, Ga4DeviceRow, Ga4PageRow,
    GscDayRow, GscDimRow, HealthResult, PropertyInfo, ProviderError, each_day,
)

_TOKEN_URL = "https://oauth2.googleapis.com/token"
_GSC_BASE = "https://www.googleapis.com/webmasters/v3"
_GA4_DATA = "https://analyticsdata.googleapis.com/v1beta"
_GA4_ADMIN = "https://analyticsadmin.googleapis.com/v1beta"

_cached: Dict[str, Any] = {"token": None, "expires_at": 0.0}
# Sync can run threaded; the token cache is process-global state.
import threading as _threading

_cache_lock = _threading.Lock()


def reset_google_cache() -> None:
    _cached["token"] = None
    _cached["expires_at"] = 0.0


def google_configured() -> bool:
    return bool(os.environ.get("GOOGLE_CLIENT_ID") and os.environ.get("GOOGLE_CLIENT_SECRET")
                and os.environ.get("GOOGLE_REFRESH_TOKEN"))


def google_access_token(client: Optional[httpx.Client] = None) -> str:
    with _cache_lock:
        if _cached["token"] and _cached["expires_at"] > time.time() + 60:
            return _cached["token"]
    if not google_configured():
        raise ProviderError("google integration not configured", retryable=False)
    own = client is None
    client = client or httpx.Client(timeout=20.0)
    try:
        res = client.post(_TOKEN_URL, data={
            "client_id": os.environ["GOOGLE_CLIENT_ID"],
            "client_secret": os.environ["GOOGLE_CLIENT_SECRET"],
            "refresh_token": os.environ["GOOGLE_REFRESH_TOKEN"],
            "grant_type": "refresh_token",
        }, headers={"content-type": "application/x-www-form-urlencoded"})
    except httpx.HTTPError as e:
        raise ProviderError("google token exchange network error", retryable=True) from None
    finally:
        if own:
            client.close()
    if res.status_code != 200:
        raise ProviderError(f"google token exchange failed ({res.status_code})",
                            retryable=res.status_code >= 500, status=res.status_code)
    data = res.json()
    with _cache_lock:
        _cached["token"] = data["access_token"]
        _cached["expires_at"] = time.time() + float(data.get("expires_in", 3600))
        return _cached["token"]


def google_fetch(client: httpx.Client, method: str, url: str, **kwargs) -> httpx.Response:
    """Request wrapper with bearer token and trafic's error mapping."""
    global _cached
    token = google_access_token(client)
    headers = {"authorization": f"Bearer {token}", "content-type": "application/json"}
    headers.update(kwargs.pop("headers", {}) or {})
    try:
        res = client.request(method, url, headers=headers, timeout=45.0, **kwargs)
    except httpx.HTTPError:
        raise ProviderError("google api network error", retryable=True) from None
    if res.status_code == 429 or res.status_code >= 500:
        raise ProviderError(f"google api {res.status_code}", retryable=True, status=res.status_code)
    if res.status_code in (401, 403):
        with _cache_lock:
            _cached["token"] = None
        raise ProviderError(f"google api auth/permission error ({res.status_code})",
                            retryable=False, status=res.status_code)
    return res


def _google_health(list_fn) -> HealthResult:
    try:
        props = list_fn()
        return HealthResult(True, "ok", f"{len(props)} properties accessible")
    except Exception as e:  # providers report, never crash the caller
        msg = redact(str(e))
        return HealthResult(False, "unconfigured" if "not configured" in msg else "error", msg)


class SearchConsoleProvider:
    name = "gsc"

    def __init__(self, client: Optional[httpx.Client] = None):
        self._client = client or httpx.Client()

    def health(self) -> HealthResult:
        return _google_health(self.list_properties)

    def list_properties(self) -> List[PropertyInfo]:
        res = google_fetch(self._client, "GET", f"{_GSC_BASE}/sites")
        if res.status_code != 200:
            raise ProviderError(f"gsc sites.list failed ({res.status_code})", status=res.status_code)
        out = []
        for e in res.json().get("siteEntry", []):
            url = e.get("siteUrl", "")
            out.append(PropertyInfo(
                external_id=url,
                display_name=url.removeprefix("sc-domain:").removeprefix("https://").removeprefix("http://").rstrip("/"),
                property_type="domain" if url.startswith("sc-domain:") else "url-prefix",
            ))
        return out

    def _query(self, property_: str, dims: List[str], from_d: str, to_d: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        page_size = 25000
        start = 0
        while True:
            from urllib.parse import quote

            res = google_fetch(
                self._client, "POST",
                f"{_GSC_BASE}/sites/{quote(property_, safe='')}/searchAnalytics/query",
                json={"startDate": from_d, "endDate": to_d, "dimensions": dims,
                      "rowLimit": page_size, "startRow": start, "dataState": "final"})
            if res.status_code != 200:
                raise ProviderError(f"gsc query failed ({res.status_code})", status=res.status_code)
            batch = res.json().get("rows", [])
            rows.extend(batch)
            if len(batch) < page_size:
                break
            start += page_size
        return rows

    def daily_metrics(self, property_: str, from_d: str, to_d: str) -> List[GscDayRow]:
        rows = self._query(property_, ["date"], from_d, to_d)
        by_date = {r["keys"][0]: r for r in rows}
        # Fill gaps with explicit zero rows so downstream charts show true zeros.
        out = []
        for d in each_day(from_d, to_d):
            r = by_date.get(d)
            out.append(GscDayRow(d, r["clicks"], r["impressions"], r["ctr"], r["position"])
                       if r else GscDayRow(d, 0, 0, 0.0, 0.0))
        return out

    def dimension_rows(self, property_: str, dim: str, from_d: str, to_d: str) -> List[GscDimRow]:
        rows = self._query(property_, ["date", dim], from_d, to_d)
        return [GscDimRow(r["keys"][0], r["clicks"], r["impressions"], r["ctr"], r["position"], dim=r["keys"][1])
                for r in rows]


class AnalyticsProvider:
    """GA4 Data API (runReport) + Admin API (accountSummaries)."""

    name = "ga4"

    def __init__(self, client: Optional[httpx.Client] = None):
        self._client = client or httpx.Client()

    def health(self) -> HealthResult:
        return _google_health(self.list_properties)

    def list_properties(self) -> List[PropertyInfo]:
        # accountSummaries lists every accessible account with its properties
        # in one paginated call (properties.list requires a filter and 400s).
        out: List[PropertyInfo] = []
        page_token = ""
        while True:
            url = f"{_GA4_ADMIN}/accountSummaries?pageSize=200" + (f"&pageToken={page_token}" if page_token else "")
            res = google_fetch(self._client, "GET", url)
            if res.status_code != 200:
                raise ProviderError(f"ga4 accountSummaries failed ({res.status_code})", status=res.status_code)
            data = res.json()
            for acc in data.get("accountSummaries", []):
                for p in acc.get("propertySummaries", []):
                    out.append(PropertyInfo(external_id=p.get("property", ""),
                                            display_name=p.get("displayName", ""),
                                            property_type="property"))
            page_token = data.get("nextPageToken", "")
            if not page_token:
                break
        return out

    def _run_report(self, property_: str, dims: List[str], metrics: List[str],
                    from_d: str, to_d: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        page_size = 10000
        offset = 0
        while True:
            res = google_fetch(self._client, "POST", f"{_GA4_DATA}/{property_}:runReport", json={
                "dateRanges": [{"startDate": from_d, "endDate": to_d}],
                "dimensions": [{"name": n} for n in dims],
                "metrics": [{"name": n} for n in metrics],
                "limit": page_size, "offset": offset,
            })
            if res.status_code != 200:
                # Incompatible dimension/metric combos surface as 400 - fail
                # loudly (the sync engine records the error) rather than
                # dropping data silently.
                raise ProviderError(f"ga4 runReport failed ({res.status_code}): {redact(res.text[:200])}",
                                    status=res.status_code)
            batch = res.json().get("rows", [])
            rows.extend(batch)
            if len(batch) < page_size:
                break
            offset += page_size
        return rows

    @staticmethod
    def _num(row: Dict[str, Any], i: int) -> float:
        vals = row.get("metricValues") or []
        try:
            return float(vals[i].get("value") or 0)
        except (IndexError, ValueError, TypeError):
            return 0.0

    @staticmethod
    def _dim(row: Dict[str, Any], i: int) -> str:
        vals = row.get("dimensionValues") or []
        try:
            return str(vals[i].get("value") or "")
        except IndexError:
            return ""

    _DAILY_METRICS = ["sessions", "totalUsers", "activeUsers", "newUsers", "screenPageViews",
                      "engagedSessions", "engagementRate", "userEngagementDuration",
                      "bounceRate"]

    def daily_metrics(self, property_: str, from_d: str, to_d: str) -> List[Ga4DayRow]:
        by_date: Dict[str, Ga4DayRow] = {}
        for r in self._run_report(property_, ["date"], self._DAILY_METRICS, from_d, to_d):
            d = self._dim(r, 0)
            engaged = self._num(r, 5)
            sessions = self._num(r, 0)
            date = f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else d
            by_date[date] = Ga4DayRow(
                date=date,
                sessions=int(sessions), total_users=int(self._num(r, 1)),
                active_users=int(self._num(r, 2)), new_users=int(self._num(r, 3)),
                views=int(self._num(r, 4)), engaged_sessions=int(engaged),
                engagement_rate=self._num(r, 6),
                avg_engagement_time=(self._num(r, 7) / engaged) if engaged else 0.0,
                bounce_rate=self._num(r, 8), organic_sessions=0)
        # GA4 has no organic-sessions metric compatible with the daily report; organic
        # sessions come from a channel-filtered report (Organic Search rows only).
        for r in self._run_report(property_, ["date", "sessionDefaultChannelGroup"], ["sessions"], from_d, to_d):
            if self._dim(r, 1) != "Organic Search":
                continue
            d = self._dim(r, 0)
            date = f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else d
            row = by_date.get(date)
            if row:
                row.organic_sessions = int(self._num(r, 0))
        return [by_date[d] for d in sorted(by_date)]

    def channels(self, property_: str, from_d: str, to_d: str) -> List[Ga4ChannelRow]:
        return [Ga4ChannelRow(self._dim(r, 0) and f"{self._dim(r, 0)[:4]}-{self._dim(r, 0)[4:6]}-{self._dim(r, 0)[6:8]}",
                              self._dim(r, 1), int(self._num(r, 0)), int(self._num(r, 1)), int(self._num(r, 2)))
                for r in self._run_report(property_, ["date", "sessionDefaultChannelGroup"],
                                          ["sessions", "totalUsers", "engagedSessions"], from_d, to_d)]

    def pages(self, property_: str, from_d: str, to_d: str) -> List[Ga4PageRow]:
        return [Ga4PageRow(self._dim(r, 0) and f"{self._dim(r, 0)[:4]}-{self._dim(r, 0)[4:6]}-{self._dim(r, 0)[6:8]}",
                           self._dim(r, 1), int(self._num(r, 0)), int(self._num(r, 1)),
                           int(self._num(r, 2)), self._num(r, 3))
                for r in self._run_report(property_, ["date", "pagePath"],
                                          ["screenPageViews", "sessions", "totalUsers", "engagementRate"], from_d, to_d)]

    def countries(self, property_: str, from_d: str, to_d: str) -> List[Ga4CountryRow]:
        return [Ga4CountryRow(self._dim(r, 0) and f"{self._dim(r, 0)[:4]}-{self._dim(r, 0)[4:6]}-{self._dim(r, 0)[6:8]}",
                              self._dim(r, 1), int(self._num(r, 0)), int(self._num(r, 1)))
                for r in self._run_report(property_, ["date", "country"],
                                          ["sessions", "totalUsers"], from_d, to_d)]

    def devices(self, property_: str, from_d: str, to_d: str) -> List[Ga4DeviceRow]:
        return [Ga4DeviceRow(self._dim(r, 0) and f"{self._dim(r, 0)[:4]}-{self._dim(r, 0)[4:6]}-{self._dim(r, 0)[6:8]}",
                             self._dim(r, 1), self._dim(r, 2), self._dim(r, 3),
                             int(self._num(r, 0)), int(self._num(r, 1)))
                for r in self._run_report(property_, ["date", "deviceCategory", "browser", "operatingSystem"],
                                          ["sessions", "totalUsers"], from_d, to_d)]
