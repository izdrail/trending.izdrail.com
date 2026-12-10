"""Yandex Webmaster API v4 adapter, ported from trafic server/src/providers/yandex.ts.

Read-only, OAuth token with webmaster:hostinfo scope.
Base: https://api.webmaster.yandex.net/v4, header "Authorization: OAuth <token>".
Host ids look like "https:example.com:443". Popular queries are aggregates
for a date window (no per-day split), so we request one-week windows and
stamp each row with the window's end date."""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.core.redact import redact
log = logging.getLogger("traffic.yandex")

from app.traffic.providers.base import (
    HealthResult, PropertyInfo, ProviderError, YandexDayRow, YandexQueryRow,
    YandexSummary, add_days, days_between,
)

BASE = "https://api.webmaster.yandex.net/v4"

# Popular-queries data only covers recent weeks; daily history reaches back ~90 days.
YANDEX_MAX_LOOKBACK_DAYS = 90
YANDEX_QUERY_WINDOW_DAYS = 7
YANDEX_MAX_QUERY_WEEKS = 13


def yandex_effective_from(from_d: str, to_d: str) -> str:
    return add_days(to_d, -YANDEX_MAX_LOOKBACK_DAYS) if days_between(from_d, to_d) > YANDEX_MAX_LOOKBACK_DAYS else from_d


def weekly_windows(from_d: str, to_d: str, max_weeks: int = YANDEX_MAX_QUERY_WEEKS) -> List[Dict[str, str]]:
    """Trailing week windows ending at to_d, newest first, clamped to from_d."""
    out: List[Dict[str, str]] = []
    end = to_d
    while len(out) < max_weeks and end >= from_d:
        start = add_days(end, -(YANDEX_QUERY_WINDOW_DAYS - 1))
        out.append({"from": max(start, from_d), "to": end})
        end = add_days(start, -1)
    return out


def host_id_to_domain(host_id: str) -> Optional[str]:
    """"https:example.com:443" -> "example.com"; None for other shapes."""
    m = re.match(r"^(https?):([^:]+):(\d+)$", host_id)
    return m.group(2).lower() if m else None


_cached_user_id: Optional[str] = None


def reset_yandex_cache() -> None:
    global _cached_user_id
    _cached_user_id = None


def _get(client: httpx.Client, path: str, params: List[Tuple[str, str]] = []) -> Any:
    token = os.environ.get("YANDEX_WEBMASTER_TOKEN")
    if not token:
        raise ProviderError("Yandex Webmaster token not configured", retryable=False)
    try:
        res = client.get(f"{BASE}{path}", params=params,
                         headers={"Authorization": f"OAuth {token}", "Accept": "application/json"},
                         timeout=30.0)
    except httpx.HTTPError as e:
        raise ProviderError("Yandex API network error", retryable=True) from None
    if res.status_code in (401, 403):
        raise ProviderError(f"Yandex API auth failed ({res.status_code}) - check the OAuth token "
                            "and its webmaster:hostinfo scope", retryable=False, status=res.status_code)
    if res.status_code == 429 or res.status_code >= 500:
        raise ProviderError(f"Yandex API throttled/unavailable ({res.status_code})",
                            retryable=True, status=res.status_code)
    if res.status_code != 200:
        detail = ""
        try:
            b = res.json()
            code = str(b.get("error_code") or "")
            msg = str(b.get("error_message") or "")
            detail = ": ".join(x for x in (code, msg) if x)
        except Exception:
            pass
        # 404 on a host usually means "no data yet"; surface as non-retryable with detail.
        raise ProviderError(f"Yandex API error {res.status_code}{': ' + detail if detail else ''}",
                            retryable=False, status=res.status_code)
    return res.json()


def _user_id(client: httpx.Client) -> str:
    global _cached_user_id
    env = os.environ.get("YANDEX_WEBMASTER_USER_ID")
    if env:
        return env
    if _cached_user_id:
        return _cached_user_id
    r = _get(client, "/user")
    if r.get("user_id") is None:
        raise ProviderError("Yandex API: user_id missing in response", retryable=True)
    _cached_user_id = str(r["user_id"])
    return _cached_user_id


def _num(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) else 0.0


def _num_or_none(v: Any) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) else None


def _day(v: Any) -> Optional[str]:
    m = re.match(r"^(\d{4}-\d{2}-\d{2})", str(v or ""))
    return m.group(1) if m else None


class YandexWebmasterProvider:
    name = "yandex"

    def __init__(self, client: Optional[httpx.Client] = None):
        self._client = client or httpx.Client()

    def health(self) -> HealthResult:
        if not os.environ.get("YANDEX_WEBMASTER_TOKEN"):
            return HealthResult(False, "unconfigured", "YANDEX_WEBMASTER_TOKEN not set")
        try:
            sites = self.list_properties()
            return HealthResult(True, "ok", f"{len(sites)} https hosts on account")
        except Exception as e:
            msg = redact(str(e))
            status = "error" if isinstance(e, ProviderError) and e.status == 401 else "unavailable"
            return HealthResult(False, status, msg)

    def list_properties(self) -> List[PropertyInfo]:
        uid = _user_id(self._client)
        r = _get(self._client, f"/user/{uid}/hosts")
        out: List[PropertyInfo] = []
        for h in r.get("hosts", []):
            hid = h.get("host_id")
            if not hid:
                continue
            domain = host_id_to_domain(hid)
            # Only https hosts: the http:// duplicate of a site must not become a second mapping.
            if not domain or not hid.startswith("https:"):
                continue
            out.append(PropertyInfo(external_id=hid, display_name=domain,
                                    property_type="unverified" if h.get("verified") is False else "host"))
        return out

    def daily_metrics(self, host_id: str, from_d: str, to_d: str) -> List[YandexDayRow]:
        uid = _user_id(self._client)
        try:
            r = _get(self._client, f"/user/{uid}/hosts/{host_id}/search-queries/all/history",
                     [("query_indicator", "TOTAL_SHOWS"), ("query_indicator", "TOTAL_CLICKS"),
                      ("query_indicator", "AVG_SHOW_POSITION"), ("date_from", from_d), ("date_to", to_d)])
        except ProviderError as e:
            # A registered host Yandex has not loaded yet answers 404 (HOST_NOT_LOADED):
            # that is "no data", not a sync failure. Auth (401/403) and 5xx still raise.
            if e.status == 404:
                # One warning per host per run (daily_metrics is the first call of a job);
                # carries the Yandex error code, never any credential material.
                log.warning("yandex host %s: %s; treating as no data for this run", host_id, e)
                return []
            raise
        ind = r.get("indicators") or {}
        by_date: Dict[str, YandexDayRow] = {}

        def row(d: str) -> YandexDayRow:
            if d not in by_date:
                by_date[d] = YandexDayRow(d, 0, 0, None)
            return by_date[d]

        for p in ind.get("TOTAL_SHOWS", []):
            if d := _day(p.get("date")):
                row(d).impressions = int(_num(p.get("value")))
        for p in ind.get("TOTAL_CLICKS", []):
            if d := _day(p.get("date")):
                row(d).clicks = int(_num(p.get("value")))
        for p in ind.get("AVG_SHOW_POSITION", []):
            if d := _day(p.get("date")):
                row(d).position = _num_or_none(p.get("value"))
        return sorted((x for x in by_date.values() if from_d <= x.date <= to_d), key=lambda x: x.date)

    def query_stats(self, host_id: str, from_d: str, to_d: str) -> List[YandexQueryRow]:
        uid = _user_id(self._client)
        out: List[YandexQueryRow] = []
        for w in weekly_windows(from_d, to_d):
            try:
                r = _get(self._client, f"/user/{uid}/hosts/{host_id}/search-queries/popular",
                         [("order_by", "TOTAL_SHOWS"), ("query_indicator", "TOTAL_SHOWS"),
                          ("query_indicator", "TOTAL_CLICKS"), ("query_indicator", "AVG_SHOW_POSITION"),
                          ("query_indicator", "AVG_CLICK_POSITION"), ("date_from", w["from"]),
                          ("date_to", w["to"]), ("limit", "500")])
            except ProviderError as e:
                # Same 404 HOST_NOT_LOADED contract as daily_metrics: no data, not a failure.
                if e.status == 404:
                    return []
                raise
            for q in r.get("queries", []):
                text = str(q.get("query_text") or "").strip()
                if not text:
                    continue
                i = q.get("indicators") or {}
                out.append(YandexQueryRow(
                    date=w["to"], query=text, clicks=round(_num(i.get("TOTAL_CLICKS"))),
                    impressions=round(_num(i.get("TOTAL_SHOWS"))),
                    avg_show_position=_num_or_none(i.get("AVG_SHOW_POSITION")),
                    avg_click_position=_num_or_none(i.get("AVG_CLICK_POSITION"))))
        return out

    def summary(self, host_id: str) -> Optional[YandexSummary]:
        uid = _user_id(self._client)
        try:
            r = _get(self._client, f"/user/{uid}/hosts/{host_id}/summary")
            return YandexSummary(sqi=_num_or_none(r.get("sqi")),
                                 searchable_pages=int(_num(r.get("searchable_pages_count"))),
                                 excluded_pages=int(_num(r.get("excluded_pages_count"))),
                                 problems=r.get("site_problems") or {})
        except ProviderError as e:
            # Summary is best-effort: a host Yandex has not indexed yet answers 404.
            if e.status == 404:
                return None
            raise
