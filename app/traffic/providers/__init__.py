"""Analytics provider adapters (step 2): gsc, ga4, bing, yandex, cloudflare.

Common protocol in base.py; every adapter takes an optional httpx.Client so
tests can inject a MockTransport. No module in this package touches the
network at import time, and a missing credential never raises - health()
reports 'unconfigured' and the sync engine marks the source unavailable."""
from app.traffic.providers.base import HealthResult, PropertyInfo, ProviderError  # noqa: F401
