"""Provider abstraction, ported from trafic server/src/providers/types.ts.

Every analytics source implements the same shape: health() plus list/daily
methods. Dashboard services only read from the database; providers only write
through the sync engine. A failing provider never blocks the others, and a
provider whose credentials are absent reports status "unavailable" (or
"unconfigured") from health() instead of raising."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class ProviderError(Exception):
    """Raised by adapters; `retryable` drives sync-engine backoff."""

    def __init__(self, message: str, retryable: bool = False, status: Optional[int] = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class NoMappingError(ProviderError):
    """The website has no mapping for this provider: skip the job quietly (not a failure,
    so Integrations and stale alerts stay green for sites a provider simply does not cover)."""

    def __init__(self, message: str):
        super().__init__(message, retryable=False)


@dataclass
class HealthResult:
    ok: bool
    status: str  # 'ok' | 'error' | 'unavailable' | 'unconfigured'
    detail: str = ""


@dataclass
class PropertyInfo:
    external_id: str       # GSC site URL ("sc-domain:example.com"), GA4 "properties/123", zone/host id
    display_name: str
    property_type: str     # GSC "domain" | "url-prefix", GA4 "property", Bing "site", CF "zone"


@dataclass
class GscDayRow:
    date: str
    clicks: int
    impressions: int
    ctr: float
    position: float


@dataclass
class GscDimRow(GscDayRow):
    dim: str = ""          # query / page / country / device value


@dataclass
class Ga4DayRow:
    date: str
    sessions: int
    total_users: int
    active_users: int
    new_users: int
    views: int
    engaged_sessions: int
    engagement_rate: float
    avg_engagement_time: float
    bounce_rate: float
    organic_sessions: int


@dataclass
class Ga4ChannelRow:
    date: str
    channel_group: str
    sessions: int
    users: int
    engaged_sessions: int


@dataclass
class Ga4PageRow:
    date: str
    page_path: str
    views: int
    sessions: int
    users: int
    engagement_rate: float


@dataclass
class Ga4CountryRow:
    date: str
    country: str
    sessions: int
    users: int


@dataclass
class Ga4DeviceRow:
    date: str
    device: str
    browser: str
    os: str
    sessions: int
    users: int


@dataclass
class BingDayRow:
    date: str
    clicks: int
    impressions: int


@dataclass
class BingQueryRow(BingDayRow):
    query: str = ""
    avg_click_position: Optional[float] = None
    avg_impression_position: Optional[float] = None


@dataclass
class BingPageRow(BingDayRow):
    page: str = ""
    avg_click_position: Optional[float] = None
    avg_impression_position: Optional[float] = None


@dataclass
class YandexDayRow:
    date: str
    clicks: int
    impressions: int
    position: Optional[float]


@dataclass
class YandexQueryRow:
    date: str              # end date of the weekly window
    query: str
    clicks: int
    impressions: int
    avg_show_position: Optional[float]
    avg_click_position: Optional[float]


@dataclass
class YandexSummary:
    sqi: Optional[float]
    searchable_pages: int
    excluded_pages: int
    problems: Dict[str, int] = field(default_factory=dict)


@dataclass
class CloudflareDayRow:
    date: str
    requests: Optional[int]
    visits: Optional[int]
    page_views: Optional[int]
    bytes: Optional[int]
    cached_requests: Optional[int]
    cached_bytes: Optional[int]
    threats: Optional[int]
    sample_interval: Optional[float]


def each_day(from_d: str, to_d: str) -> List[str]:
    """Inclusive YYYY-MM-DD list."""
    import datetime as _dt

    a = _dt.date.fromisoformat(from_d)
    b = _dt.date.fromisoformat(to_d)
    out: List[str] = []
    while a <= b:
        out.append(a.isoformat())
        a += _dt.timedelta(days=1)
    return out


def add_days(d: str, n: int) -> str:
    import datetime as _dt

    return (_dt.date.fromisoformat(d) + _dt.timedelta(days=n)).isoformat()


def days_between(from_d: str, to_d: str) -> int:
    import datetime as _dt

    return (_dt.date.fromisoformat(to_d) - _dt.date.fromisoformat(from_d)).days


def today() -> str:
    import datetime as _dt

    return _dt.datetime.now(_dt.timezone.utc).date().isoformat()
