"""Cloudflare GraphQL Analytics adapter, ported from trafic server/src/providers/cloudflare.ts.

Read-only API token with Zone Analytics Read + Zone Read on all zones.
Visits come from httpRequestsAdaptiveGroups with requestSource "eyeball"
(Cloudflare's referrer-based visit metric; includes bots and is NOT a GA4
session). Requests, page views, bytes, cached and threat totals come from
whichever rollup dataset the zone's plan exposes: httpRequests1dGroups is
preferred (daily grain, longest retention), then 1h, then 1m. Reported sums
are already extrapolated by Cloudflare: never multiply by sampleInterval; it
is kept as provenance only. Out-of-retention fields are stored as None
rather than failing the day."""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

import httpx

from app.core.redact import redact
from app.traffic.providers.base import (
    CloudflareDayRow, HealthResult, PropertyInfo, ProviderError, add_days,
    each_day, today,
)

REST_BASE = "https://api.cloudflare.com/client/v4"
GRAPHQL = f"{REST_BASE}/graphql"

ROLLUP_DATASETS = ("httpRequests1dGroups", "httpRequests1hGroups", "httpRequests1mGroups")
ROLLUP_FIELDS = ("requests", "pageViews", "bytes", "cachedRequests", "cachedBytes", "threats")

# The user budget is 300 queries / 5 minutes; a full historical import exceeds
# it no matter the pace, so rate-limit errors are retryable and the engine's
# backoff spreads the rest. The pace only smooths the burst.
PACE_S = 0.3


def cloudflare_effective_from(from_d: str, not_older_than_sec: float, today_d: str) -> str:
    """Earliest day a dataset can still serve, clamped into the requested range.

    Cloudflare measures notOlderThan from the current timestamp, not from day
    boundaries, so the oldest nominally allowed UTC day is still a few hours
    too old and is rejected ("cannot request data older than ..."). Drop it:
    the clamp uses retentionDays - 1 so every queried day is complete and
    comfortably inside the window."""
    days = max(0, int(not_older_than_sec // 86400) - 1)
    earliest = add_days(today_d, -days)
    return max(from_d, earliest)


def aggregate_rollup(groups: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """Sum one day's rollup groups. A field missing from every group stays None
    (the zone/plan does not report it); an empty group list means Cloudflare
    returned nothing for the day, so every field is None, not zero."""
    acc: Dict[str, Optional[float]] = {}
    for f in ROLLUP_FIELDS:
        total = 0.0
        seen = False
        for g in groups:
            v = (g.get("sum") or {}).get(f)
            if isinstance(v, (int, float)):
                total += v
                seen = True
        acc[f] = total if seen else None
    return acc


def _one_zone(data: Dict[str, Any]) -> Dict[str, Any]:
    """Exactly one zone must answer a zone-scoped query; zero usually means the token cannot see it."""
    zones = ((data.get("viewer") or {}).get("zones"))
    if not isinstance(zones, list) or len(zones) != 1:
        raise ProviderError("Cloudflare GraphQL: expected exactly one zone - check the zone id and token scope",
                            retryable=False)
    return zones[0]


def _token() -> str:
    t = os.environ.get("CLOUDFLARE_ANALYTICS_TOKEN")
    if not t:
        raise ProviderError("Cloudflare analytics token not configured", retryable=False)
    return t


SETTINGS_QUERY = """query CfSettings($zoneTag: string) {
  viewer { zones(filter: { zoneTag: $zoneTag }) {
    settings {
      httpRequestsAdaptiveGroups { enabled maxDuration notOlderThan maxPageSize }
      httpRequests1dGroups { enabled maxDuration notOlderThan maxPageSize }
      httpRequests1hGroups { enabled maxDuration notOlderThan maxPageSize }
      httpRequests1mGroups { enabled maxDuration notOlderThan maxPageSize }
    }
  } }
}"""

_SUMS = "sum { requests pageViews bytes cachedRequests cachedBytes threats }"


def _daily_query(with_edge: bool, rollup: Optional[str]) -> str:
    """One totals query per UTC day; nodes are included only when that dataset
    can serve the day. 1d filters on Date and returns one group; 1h/1m filter
    on Time and return one group per hour/minute, summed by aggregate_rollup."""
    edge = ('edge: httpRequestsAdaptiveGroups(limit: 1, filter: { datetime_geq: $start, datetime_lt: $end, '
            'requestSource: "eyeball" }) { sum { visits } avg { sampleInterval } }') if with_edge else ""
    roll = ""
    date_var = ""
    if rollup == "httpRequests1dGroups":
        date_var = ", $date: Date"
        roll = f"rollup: httpRequests1dGroups(limit: 10, filter: {{ date_geq: $date, date_leq: $date }}) {{ {_SUMS} }}"
    elif rollup in ("httpRequests1hGroups", "httpRequests1mGroups"):
        limit = 100 if rollup == "httpRequests1hGroups" else 2000
        roll = f"rollup: {rollup}(limit: {limit}, filter: {{ datetime_geq: $start, datetime_lt: $end }}) {{ {_SUMS} }}"
    return (f"query CfDaily($zoneTag: string, $start: Time, $end: Time{date_var}) {{\n"
            f"  viewer {{ zones(filter: {{ zoneTag: $zoneTag }}) {{ {edge} {roll} }} }}\n}}")


class CloudflareAnalyticsProvider:
    name = "cloudflare"

    def __init__(self, client: Optional[httpx.Client] = None):
        self._client = client or httpx.Client()
        self._settings_cache: Dict[str, Dict[str, Any]] = {}

    # -- transport ----------------------------------------------------------
    def _request(self, method: str, url: str, **kwargs) -> Dict[str, Any]:
        try:
            res = self._client.request(method, url, timeout=30.0, **kwargs)
        except httpx.HTTPError as e:
            raise ProviderError("Cloudflare API network error", retryable=True) from None
        if res.status_code in (401, 403):
            raise ProviderError(f"Cloudflare API auth failed ({res.status_code}) - check the token and its "
                                "Zone Analytics Read / Zone Read permissions", retryable=False, status=res.status_code)
        if res.status_code == 429 or res.status_code >= 500:
            raise ProviderError(f"Cloudflare API throttled/unavailable ({res.status_code})",
                                retryable=True, status=res.status_code)
        if res.status_code != 200:
            raise ProviderError(f"Cloudflare API error {res.status_code}", retryable=False, status=res.status_code)
        return res.json()

    def _rest(self, path: str, params: List[tuple] = []) -> Dict[str, Any]:
        body = self._request("GET", f"{REST_BASE}{path}",
                             params=params, headers={"Authorization": f"Bearer {_token()}",
                                                     "Accept": "application/json"})
        if body.get("success") is False:
            msgs = "; ".join(m for e in body.get("errors", []) if (m := e.get("message")))
            raise ProviderError(f"Cloudflare API error{': ' + msgs if msgs else ''}", retryable=False)
        return body

    def _graphql(self, query: str, variables: Dict[str, Any]) -> Dict[str, Any]:
        body = self._request("POST", GRAPHQL, json={"query": query, "variables": variables},
                             headers={"Authorization": f"Bearer {_token()}",
                                      "content-type": "application/json", "Accept": "application/json"})
        errors = body.get("errors")
        if isinstance(errors, list) and errors:
            msgs = "; ".join(m for e in errors if (m := e.get("message")))
            # Rate limiting arrives as a GraphQL error on HTTP 200, not as a 429.
            import re as _re

            raise ProviderError(f"Cloudflare GraphQL error: {msgs}",
                                retryable=bool(_re.search(r"rate ?limit|budget depleted", msgs, _re.I)))
        if body.get("data") is None:
            raise ProviderError("Cloudflare GraphQL response has no data", retryable=True)
        return body["data"]

    # -- provider API -------------------------------------------------------
    def health(self) -> HealthResult:
        if not os.environ.get("CLOUDFLARE_ANALYTICS_TOKEN"):
            return HealthResult(False, "unconfigured", "CLOUDFLARE_ANALYTICS_TOKEN not set")
        try:
            zones = self.list_properties()
            return HealthResult(True, "ok", f"{len(zones)} zones on account")
        except Exception as e:
            msg = redact(str(e))
            status = "error" if isinstance(e, ProviderError) and e.status == 401 else "unavailable"
            return HealthResult(False, status, msg)

    def list_properties(self) -> List[PropertyInfo]:
        out: List[PropertyInfo] = []
        page, total_pages = 1, 1
        while page <= total_pages:
            r = self._rest("/zones", [("per_page", "50"), ("page", str(page))])
            for z in r.get("result") or []:
                if not z.get("id") or not z.get("name"):
                    continue
                out.append(PropertyInfo(external_id=z["id"], display_name=z["name"].lower(),
                                        property_type=z.get("status") or "zone"))
            total_pages = int((r.get("result_info") or {}).get("total_pages") or 1)
            page += 1
        return out

    def _settings(self, zone_id: str) -> Dict[str, Any]:
        cached = self._settings_cache.get(zone_id)
        if cached:
            return cached
        data = self._graphql(SETTINGS_QUERY, {"zoneTag": zone_id})
        s = _one_zone(data).get("settings") or {}

        def clean(n: Any) -> Optional[Dict[str, Any]]:
            if not isinstance(n, dict) or n.get("enabled") is not True:
                return None
            not_older = n.get("notOlderThan")
            if not isinstance(not_older, (int, float)) or not_older < 1:
                return None
            return {"notOlderThan": float(not_older)}

        # Plans differ in which rollup datasets they expose: pick the first
        # enabled one, preferring the coarsest grain (1d > 1h > 1m) since it
        # has the longest retention and the fewest groups to sum.
        rollup = None
        for dataset in ROLLUP_DATASETS:
            node = clean(s.get(dataset))
            if node:
                rollup = {"dataset": dataset, "node": node}
                break
        out = {"adaptive": clean(s.get("httpRequestsAdaptiveGroups")), "rollup": rollup}
        if not out["adaptive"] and not out["rollup"]:
            raise ProviderError("Cloudflare analytics datasets are not enabled for this zone/plan", retryable=False)
        self._settings_cache[zone_id] = out
        return out

    def daily_metrics(self, zone_id: str, from_d: str, to_d: str,
                      pace: bool = True) -> List[CloudflareDayRow]:
        s = self._settings(zone_id)
        t = today()
        edge_from = cloudflare_effective_from(from_d, s["adaptive"]["notOlderThan"], t) if s["adaptive"] else None
        roll_from = (cloudflare_effective_from(from_d, s["rollup"]["node"]["notOlderThan"], t)
                     if s["rollup"] else None)
        days = each_day(from_d, to_d)
        out: List[CloudflareDayRow] = []
        for i, d in enumerate(days):
            with_edge = bool(edge_from) and d >= edge_from
            roll_dataset = s["rollup"]["dataset"] if (s["rollup"] and roll_from and d >= roll_from) else None
            if not with_edge and not roll_dataset:
                continue  # outside every dataset's retention
            variables: Dict[str, Any] = {"zoneTag": zone_id, "start": f"{d}T00:00:00Z",
                                         "end": f"{add_days(d, 1)}T00:00:00Z"}
            if roll_dataset == "httpRequests1dGroups":
                variables["date"] = d
            try:
                data = self._graphql(_daily_query(with_edge, roll_dataset), variables)
            except ProviderError as e:
                # Retention edge: the day aged out between the settings read
                # and the query. Skip it instead of failing the whole range.
                if "cannot request data older than" in str(e):
                    continue
                raise
            zone = _one_zone(data)
            edge = (zone.get("edge") or [None])[0] if with_edge else None
            roll = aggregate_rollup(zone.get("rollup") or []) if roll_dataset else None
            out.append(CloudflareDayRow(
                date=d,
                requests=int(roll["requests"]) if roll and roll["requests"] is not None else None,
                visits=int(edge["sum"]["visits"]) if edge and isinstance((edge.get("sum") or {}).get("visits"), (int, float)) else None,
                page_views=int(roll["pageViews"]) if roll and roll["pageViews"] is not None else None,
                bytes=int(roll["bytes"]) if roll and roll["bytes"] is not None else None,
                cached_requests=int(roll["cachedRequests"]) if roll and roll["cachedRequests"] is not None else None,
                cached_bytes=int(roll["cachedBytes"]) if roll and roll["cachedBytes"] is not None else None,
                threats=int(roll["threats"]) if roll and roll["threats"] is not None else None,
                sample_interval=(edge.get("avg") or {}).get("sampleInterval") if edge else None))
            if pace and i < len(days) - 1:
                time.sleep(PACE_S)
        return out
