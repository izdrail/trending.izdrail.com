"""Step 2 tests: provider adapters against recorded fixtures via httpx.MockTransport.

No network: every adapter under test is constructed with a client bound to a
MockTransport whose handler replays recorded API responses."""
import json

import httpx
import pytest

from app.traffic.providers import base
from app.traffic.providers.base import ProviderError
from app.traffic.providers import bing as bing_mod
from app.traffic.providers import cloudflare as cf_mod
from app.traffic.providers import google as google_mod
from app.traffic.providers import yandex as yandex_mod


def make_client(routes):
    """routes: {(method, path_prefix_or_url): (status, json_body) | Exception class}"""
    def handler(request: httpx.Request) -> httpx.Response:
        key = (request.method, str(request.url).split("?")[0])
        # longest prefix wins so /user does not shadow /user/42/hosts/...
        for (m, p), v in sorted(routes.items(), key=lambda kv: -len(kv[0][1])):
            if m == key[0] and key[1].startswith(p):
                if isinstance(v, type) and issubclass(v, Exception):
                    raise v("boom")
                status, body = v
                return httpx.Response(status, json=body)
        raise AssertionError(f"unmocked request: {request.method} {request.url}")
    return httpx.Client(transport=httpx.MockTransport(handler))


# -- helpers ---------------------------------------------------------------

def test_each_day_and_add_days():
    assert base.each_day("2026-11-29", "2026-12-02") == ["2026-11-29", "2026-11-30", "2026-12-01", "2026-12-02"]
    assert base.add_days("2026-12-01", -7) == "2026-11-24"
    assert base.days_between("2026-09-01", "2026-12-01") == 91


# -- google -----------------------------------------------------------------

TOKEN_ROUTE = {("POST", "https://oauth2.googleapis.com/token"): (200, {"access_token": "ya29.test", "expires_in": 3600})}


@pytest.fixture(autouse=True)
def google_env(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "cid")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "csecret")
    monkeypatch.setenv("GOOGLE_REFRESH_TOKEN", "rtoken")
    google_mod.reset_google_cache()
    yield
    google_mod.reset_google_cache()


def test_gsc_daily_fills_gaps_with_zeros():
    routes = dict(TOKEN_ROUTE)
    routes[("POST", "https://www.googleapis.com/webmasters/v3/sites/sc-domain%3Aexample.com/searchAnalytics/query")] = (
        200, {"rows": [
            {"keys": ["2026-12-01"], "clicks": 5, "impressions": 100, "ctr": 0.05, "position": 3.2},
            {"keys": ["2026-12-03"], "clicks": 2, "impressions": 40, "ctr": 0.05, "position": 4.0},
        ]})
    p = google_mod.SearchConsoleProvider(client=make_client(routes))
    rows = p.daily_metrics("sc-domain:example.com", "2026-12-01", "2026-12-03")
    assert [(r.date, r.clicks, r.impressions) for r in rows] == [
        ("2026-12-01", 5, 100), ("2026-12-02", 0, 0), ("2026-12-03", 2, 40)]
    assert rows[0].position == 3.2


def test_gsc_list_properties_types():
    routes = dict(TOKEN_ROUTE)
    routes[("GET", "https://www.googleapis.com/webmasters/v3/sites")] = (200, {"siteEntry": [
        {"siteUrl": "sc-domain:example.com", "permissionLevel": "siteOwner"},
        {"siteUrl": "https://foo.example.com/", "permissionLevel": "siteFullUser"}]})
    p = google_mod.SearchConsoleProvider(client=make_client(routes))
    props = p.list_properties()
    assert props[0].property_type == "domain" and props[0].display_name == "example.com"
    assert props[1].property_type == "url-prefix" and props[1].display_name == "foo.example.com"


def test_ga4_daily_metrics_row_mapping():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and str(request.url).startswith("https://oauth2.googleapis.com/token"):
            return httpx.Response(200, json={"access_token": "ya29.test", "expires_in": 3600})
        if request.method == "POST" and ":runReport" in str(request.url):
            body = json.loads(request.content)
            dims = [d["name"] for d in body.get("dimensions", [])]
            metrics = [m["name"] for m in body.get("metrics", [])]
            assert "organicGoogleSearchSessions" not in metrics  # invalid GA4 metric, must never be requested
            if dims == ["date", "sessionDefaultChannelGroup"]:
                return httpx.Response(200, json={"rows": [
                    {"dimensionValues": [{"value": "20261201"}, {"value": "Organic Search"}],
                     "metricValues": [{"value": "3"}]},
                    {"dimensionValues": [{"value": "20261201"}, {"value": "Direct"}],
                     "metricValues": [{"value": "4"}]}]})
            return httpx.Response(200, json={"rows": [
                {"dimensionValues": [{"value": "20261201"}],
                 "metricValues": [{"value": "10"}, {"value": "8"}, {"value": "7"}, {"value": "5"}, {"value": "30"},
                                  {"value": "6"}, {"value": "0.6"}, {"value": "120"}, {"value": "0.4"}]}]})
        raise AssertionError(f"unmocked request: {request.method} {request.url}")
    p = google_mod.AnalyticsProvider(client=httpx.Client(transport=httpx.MockTransport(handler)))
    r = p.daily_metrics("properties/123", "2026-12-01", "2026-12-01")[0]
    assert r.date == "2026-12-01" and r.sessions == 10 and r.views == 30
    assert r.avg_engagement_time == 20.0 and r.organic_sessions == 3


def test_google_missing_creds_is_unconfigured(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    google_mod.reset_google_cache()
    h = google_mod.SearchConsoleProvider(client=make_client({})).health()
    assert not h.ok and h.status == "unconfigured"


def test_google_401_clears_token_cache():
    routes = dict(TOKEN_ROUTE)
    routes[("GET", "https://www.googleapis.com/webmasters/v3/sites")] = (401, {"error": "unauthorized"})
    p = google_mod.SearchConsoleProvider(client=make_client(routes))
    with pytest.raises(ProviderError) as ei:
        p.list_properties()
    assert not ei.value.retryable and ei.value.status == 401
    assert google_mod._cached["token"] is None


# -- bing --------------------------------------------------------------------

def test_bing_daily_filters_range_and_parses_dates(monkeypatch):
    monkeypatch.setenv("BING_WEBMASTER_API_KEY", "k")
    routes = {("GET", "https://ssl.bing.com/webmaster/api.svc/json/GetRankAndTrafficStats"): (200, {"d": [
        {"Date": "2026-11-20T00:00:00-08:00", "Clicks": 1, "Impressions": 10},
        {"Date": "/Date(1764547200000)/", "Clicks": 2, "Impressions": 20},  # 2025-12-01, outside range
        {"Date": "2026-12-02T00:00:00", "Clicks": 3, "Impressions": 30},
    ]})}
    p = bing_mod.BingWebmasterProvider(client=make_client(routes))
    rows = p.daily_metrics("https://example.com", "2026-11-25", "2026-12-05")
    assert [(r.date, r.clicks) for r in rows] == [("2026-12-02", 3)]


def test_bing_error_code_mapping(monkeypatch):
    monkeypatch.setenv("BING_WEBMASTER_API_KEY", "k")
    routes = {("GET", "https://ssl.bing.com/webmaster/api.svc/json/GetUserSites"): (200, {"ErrorCode": 2, "Message": "bad key"})}
    p = bing_mod.BingWebmasterProvider(client=make_client(routes))
    with pytest.raises(ProviderError) as ei:
        p.list_properties()
    assert not ei.value.retryable and "bad key" in str(ei.value)


def test_bing_effective_from_clamps_to_90_days():
    assert bing_mod.bing_effective_from("2026-01-01", "2026-12-01") == "2026-09-02"
    assert bing_mod.bing_effective_from("2026-11-15", "2026-12-01") == "2026-11-15"


def test_bing_missing_key_unconfigured(monkeypatch):
    monkeypatch.delenv("BING_WEBMASTER_API_KEY", raising=False)
    h = bing_mod.BingWebmasterProvider(client=make_client({})).health()
    assert not h.ok and h.status == "unconfigured"


# -- yandex ------------------------------------------------------------------

def test_yandex_weekly_windows_and_host_id():
    wins = yandex_mod.weekly_windows("2026-11-01", "2026-12-07", max_weeks=3)
    assert wins[0] == {"from": "2026-12-01", "to": "2026-12-07"}
    assert wins[-1]["from"] == "2026-11-17"
    assert yandex_mod.host_id_to_domain("https:example.com:443") == "example.com"
    assert yandex_mod.host_id_to_domain("junk") is None


def test_yandex_daily_merges_indicators(monkeypatch):
    monkeypatch.setenv("YANDEX_WEBMASTER_TOKEN", "t")
    yandex_mod.reset_yandex_cache()
    routes = {
        ("GET", "https://api.webmaster.yandex.net/v4/user"): (200, {"user_id": 42}),
        ("GET", "https://api.webmaster.yandex.net/v4/user/42/hosts/https:example.com:443/search-queries/all/history"):
            (200, {"indicators": {
                "TOTAL_SHOWS": [{"date": "2026-12-01", "value": 100}, {"date": "2026-12-02", "value": 50}],
                "TOTAL_CLICKS": [{"date": "2026-12-01", "value": 4}],
                "AVG_SHOW_POSITION": [{"date": "2026-12-01", "value": 12.5}]}}),
    }
    p = yandex_mod.YandexWebmasterProvider(client=make_client(routes))
    rows = p.daily_metrics("https:example.com:443", "2026-12-01", "2026-12-02")
    assert rows[0].clicks == 4 and rows[0].impressions == 100 and rows[0].position == 12.5
    assert rows[1].clicks == 0 and rows[1].impressions == 50


def test_yandex_summary_404_is_none(monkeypatch):
    monkeypatch.setenv("YANDEX_WEBMASTER_TOKEN", "t")
    yandex_mod.reset_yandex_cache()
    routes = {
        ("GET", "https://api.webmaster.yandex.net/v4/user"): (200, {"user_id": 42}),
        ("GET", "https://api.webmaster.yandex.net/v4/user/42/hosts/https:new.example:443/summary"):
            (404, {"error_code": "HOST_NOT_INDEXED"}),
    }
    p = yandex_mod.YandexWebmasterProvider(client=make_client(routes))
    assert p.summary("https:new.example:443") is None


# -- cloudflare ---------------------------------------------------------------

def test_cf_aggregate_rollup_none_vs_zero():
    groups = [{"sum": {"requests": 5, "pageViews": 3}}, {"sum": {"requests": 2}}]
    acc = cf_mod.aggregate_rollup(groups)
    assert acc["requests"] == 7 and acc["pageViews"] == 3
    assert acc["bytes"] is None  # never reported -> None, not 0
    assert cf_mod.aggregate_rollup([])["requests"] is None


def test_cf_effective_from_drops_boundary_day():
    # 30-day retention: the 30th day back is only hours inside the window, drop it
    assert cf_mod.cloudflare_effective_from("2026-11-01", 30 * 86400, "2026-12-09") == "2026-11-10"


def test_cf_daily_metrics_1d_rollup(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ANALYTICS_TOKEN", "t")
    routes = {}
    def graphql_handler_body(request):
        body = json.loads(request.content)
        if "CfSettings" in body["query"]:
            return {"data": {"viewer": {"zones": [{"settings": {
                "httpRequestsAdaptiveGroups": {"enabled": True, "maxDuration": 0, "notOlderThan": 31 * 86400, "maxPageSize": 0},
                "httpRequests1dGroups": {"enabled": True, "maxDuration": 0, "notOlderThan": 90 * 86400, "maxPageSize": 0},
                "httpRequests1hGroups": None, "httpRequests1mGroups": None}}]}}}
        return {"data": {"viewer": {"zones": [{
            "edge": [{"sum": {"visits": 12}, "avg": {"sampleInterval": 1.0}}],
            "rollup": [{"sum": {"requests": 100, "pageViews": 80, "bytes": 5000,
                                 "cachedRequests": 40, "cachedBytes": 2000, "threats": 1}}]}]}}}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=graphql_handler_body(request))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    p = cf_mod.CloudflareAnalyticsProvider(client=client)
    rows = p.daily_metrics("zone123", base.today(), base.today(), pace=False)
    assert len(rows) == 1
    r = rows[0]
    assert r.visits == 12 and r.requests == 100 and r.cached_requests == 40 and r.threats == 1
    assert r.sample_interval == 1.0


def test_cf_missing_token_unconfigured(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ANALYTICS_TOKEN", raising=False)
    h = cf_mod.CloudflareAnalyticsProvider(client=make_client({})).health()
    assert not h.ok and h.status == "unconfigured"


def test_cf_retention_edge_day_skipped(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ANALYTICS_TOKEN", "t")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "CfSettings" in body["query"]:
            return httpx.Response(200, json={"data": {"viewer": {"zones": [{"settings": {
                "httpRequestsAdaptiveGroups": None,
                "httpRequests1dGroups": {"enabled": True, "maxDuration": 0, "notOlderThan": 400 * 86400, "maxPageSize": 0},
                "httpRequests1hGroups": None, "httpRequests1mGroups": None}}]}}})
        return httpx.Response(200, json={"errors": [{"message": "cannot request data older than 2026-12-01"}]})

    p = cf_mod.CloudflareAnalyticsProvider(client=httpx.Client(transport=httpx.MockTransport(handler)))
    rows = p.daily_metrics("zone123", base.today(), base.today(), pace=False)
    assert rows == []  # aged-out day skipped, range not failed


# -- registry -----------------------------------------------------------------

def test_health_all_never_raises(monkeypatch):
    for v in ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "GOOGLE_REFRESH_TOKEN",
              "BING_WEBMASTER_API_KEY", "YANDEX_WEBMASTER_TOKEN", "CLOUDFLARE_ANALYTICS_TOKEN"):
        monkeypatch.delenv(v, raising=False)
    from app.traffic.providers import registry

    health = registry.health_all()
    assert set(health) == {"gsc", "ga4", "bing", "yandex", "cloudflare"}
    assert all(not h.ok and h.status in ("unconfigured", "unavailable") for h in health.values())
