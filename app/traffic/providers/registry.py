"""Provider registry: one adapter per analytics source, built from env.

Ported from trafic server/src/providers/registry.ts. A source whose
credentials are absent still appears here; its health() reports
'unconfigured' and sync records the source unavailable instead of crashing."""
from __future__ import annotations

from typing import Dict

from app.traffic.providers.base import HealthResult
from app.traffic.providers.bing import BingWebmasterProvider
from app.traffic.providers.cloudflare import CloudflareAnalyticsProvider
from app.traffic.providers.google import AnalyticsProvider, SearchConsoleProvider
from app.traffic.providers.yandex import YandexWebmasterProvider

PROVIDER_NAMES = ("gsc", "ga4", "bing", "yandex", "cloudflare")


def get_providers() -> Dict[str, object]:
    return {
        "gsc": SearchConsoleProvider(),
        "ga4": AnalyticsProvider(),
        "bing": BingWebmasterProvider(),
        "yandex": YandexWebmasterProvider(),
        "cloudflare": CloudflareAnalyticsProvider(),
    }


def health_all() -> Dict[str, HealthResult]:
    """Health for every source; a broken source is a result, never an exception."""
    out: Dict[str, HealthResult] = {}
    for name, provider in get_providers().items():
        try:
            out[name] = provider.health()
        except Exception as e:  # belt and braces: adapters already catch
            out[name] = HealthResult(False, "error", str(e)[:200])
    return out
