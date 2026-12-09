"""Traffic tables (tr_ prefix). Mirrors trafic.izdrail.com's schema (post-v8 state)
with the same natural unique keys so sync upserts stay idempotent. Daily-grain
dates are stored as ISO strings (YYYY-MM-DD), matching the source app; timestamps
are DateTime. Dropped from the source schema: sessions (Trending auth), audit
trail, competitors and the ahrefs snapshot family (the source dropped those too),
and every demo flag (real data only).
"""
from datetime import datetime

from sqlalchemy import (Column, DateTime, Float, ForeignKey, Index, Integer, String, Text,
                        UniqueConstraint)

from app.db.session import Base

DAY = String(10)  # YYYY-MM-DD


EXCLUDED_DOMAINS = frozenset({"bmwtutorials.com", "ourrainwater.com"})


def is_excluded_domain(domain: str) -> bool:
    d = (domain or "").lower().rstrip(".")
    return any(d == e or d.endswith("." + e) for e in EXCLUDED_DOMAINS)


class TrWebsite(Base):
    __tablename__ = "tr_websites"
    id = Column(Integer, primary_key=True)
    domain = Column(String(300), nullable=False, unique=True)
    display_name = Column(String(300), nullable=False)
    active = Column(Integer, nullable=False, default=1)
    first_discovered_at = Column(DateTime)
    last_synced_at = Column(DateTime)
    sync_enabled = Column(Integer, nullable=False, default=1)
    notes = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class TrProviderConnection(Base):
    __tablename__ = "tr_provider_connections"
    id = Column(Integer, primary_key=True)
    provider = Column(String(20), nullable=False, unique=True)  # gsc | ga4 | bing | yandex | cloudflare
    status = Column(String(20), nullable=False, default="unknown")  # ok | error | unavailable | unconfigured
    last_check_at = Column(DateTime)
    last_error = Column(Text)
    detail = Column(Text)


class TrProviderProperty(Base):
    __tablename__ = "tr_provider_properties"
    id = Column(Integer, primary_key=True)
    provider = Column(String(20), nullable=False)
    external_id = Column(String(500), nullable=False)  # GSC site URL, GA4 property id, zone id, host id
    display_name = Column(String(300))
    property_type = Column(String(50))
    discovered_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    __table_args__ = (UniqueConstraint("provider", "external_id", name="uq_tr_property"),)


class TrWebsiteProviderMapping(Base):
    __tablename__ = "tr_website_provider_mappings"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    provider = Column(String(20), nullable=False)
    external_id = Column(String(500), nullable=False)
    __table_args__ = (UniqueConstraint("website_id", "provider", name="uq_tr_mapping"),)


class TrSyncJob(Base):
    __tablename__ = "tr_sync_jobs"
    id = Column(Integer, primary_key=True)
    provider = Column(String(20), nullable=False)
    website_id = Column(Integer, ForeignKey("tr_websites.id"))
    date_from = Column(DAY, nullable=False)
    date_to = Column(DAY, nullable=False)
    status = Column(String(20), nullable=False, default="queued")  # queued | running | done | failed
    attempts = Column(Integer, nullable=False, default=0)
    max_attempts = Column(Integer, nullable=False, default=5)
    next_retry_at = Column(DateTime)
    records_read = Column(Integer, nullable=False, default=0)
    records_written = Column(Integer, nullable=False, default=0)
    error = Column(Text)
    queued_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    started_at = Column(DateTime)
    finished_at = Column(DateTime)
    __table_args__ = (Index("ix_tr_sync_jobs_status", "status", "next_retry_at"),)


class TrSyncLog(Base):
    __tablename__ = "tr_sync_logs"
    id = Column(Integer, primary_key=True)
    job_id = Column(Integer, ForeignKey("tr_sync_jobs.id"))
    provider = Column(String(20), nullable=False)
    website_id = Column(Integer)
    level = Column(String(10), nullable=False, default="info")
    message = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)


class TrGscDaily(Base):
    __tablename__ = "tr_daily_gsc_metrics"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False, default="gsc")
    clicks = Column(Integer, nullable=False)
    impressions = Column(Integer, nullable=False)
    ctr = Column(Float, nullable=False)
    position = Column(Float, nullable=False)
    __table_args__ = (UniqueConstraint("website_id", "date", "source", name="uq_tr_gsc_daily"),)


class TrGscQuery(Base):
    __tablename__ = "tr_gsc_queries"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False, default="gsc")
    query = Column(String(500), nullable=False)
    clicks = Column(Integer, nullable=False)
    impressions = Column(Integer, nullable=False)
    ctr = Column(Float, nullable=False)
    position = Column(Float, nullable=False)
    __table_args__ = (
        UniqueConstraint("website_id", "date", "query", "source", name="uq_tr_gsc_query"),
        Index("ix_tr_gsc_queries_lookup", "website_id", "query", "date"),
    )


class TrGscPage(Base):
    __tablename__ = "tr_gsc_pages"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False, default="gsc")
    page = Column(String(1000), nullable=False)
    clicks = Column(Integer, nullable=False)
    impressions = Column(Integer, nullable=False)
    ctr = Column(Float, nullable=False)
    position = Column(Float, nullable=False)
    __table_args__ = (UniqueConstraint("website_id", "date", "page", "source", name="uq_tr_gsc_page"),)


class TrGscCountry(Base):
    __tablename__ = "tr_gsc_countries"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False, default="gsc")
    country = Column(String(10), nullable=False)
    clicks = Column(Integer, nullable=False)
    impressions = Column(Integer, nullable=False)
    __table_args__ = (UniqueConstraint("website_id", "date", "country", "source", name="uq_tr_gsc_country"),)


class TrGscDevice(Base):
    __tablename__ = "tr_gsc_devices"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False, default="gsc")
    device = Column(String(20), nullable=False)
    clicks = Column(Integer, nullable=False)
    impressions = Column(Integer, nullable=False)
    __table_args__ = (UniqueConstraint("website_id", "date", "device", "source", name="uq_tr_gsc_device"),)


class TrGa4Daily(Base):
    __tablename__ = "tr_daily_ga4_metrics"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False, default="ga4")
    sessions = Column(Integer, nullable=False)
    total_users = Column(Integer, nullable=False)
    active_users = Column(Integer, nullable=False)
    new_users = Column(Integer, nullable=False)
    views = Column(Integer, nullable=False)
    engaged_sessions = Column(Integer, nullable=False)
    engagement_rate = Column(Float, nullable=False)
    avg_engagement_time = Column(Float, nullable=False)
    bounce_rate = Column(Float, nullable=False)
    organic_sessions = Column(Integer, nullable=False, default=0)
    __table_args__ = (UniqueConstraint("website_id", "date", "source", name="uq_tr_ga4_daily"),)


class TrGa4Channel(Base):
    __tablename__ = "tr_ga4_channels"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False, default="ga4")
    channel_group = Column(String(100), nullable=False)
    sessions = Column(Integer, nullable=False)
    users = Column(Integer, nullable=False)
    engaged_sessions = Column(Integer, nullable=False)
    __table_args__ = (UniqueConstraint("website_id", "date", "channel_group", "source", name="uq_tr_ga4_channel"),)


class TrGa4Page(Base):
    __tablename__ = "tr_ga4_pages"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False, default="ga4")
    page_path = Column(String(1000), nullable=False)
    views = Column(Integer, nullable=False)
    sessions = Column(Integer, nullable=False)
    users = Column(Integer, nullable=False)
    engagement_rate = Column(Float, nullable=False)
    __table_args__ = (UniqueConstraint("website_id", "date", "page_path", "source", name="uq_tr_ga4_page"),)


class TrGa4Country(Base):
    __tablename__ = "tr_ga4_countries"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False, default="ga4")
    country = Column(String(10), nullable=False)
    sessions = Column(Integer, nullable=False)
    users = Column(Integer, nullable=False)
    __table_args__ = (UniqueConstraint("website_id", "date", "country", "source", name="uq_tr_ga4_country"),)


class TrGa4Device(Base):
    __tablename__ = "tr_ga4_devices"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False, default="ga4")
    device = Column(String(20), nullable=False)
    browser = Column(String(50), nullable=False)
    os = Column(String(50), nullable=False)
    sessions = Column(Integer, nullable=False)
    users = Column(Integer, nullable=False)
    __table_args__ = (UniqueConstraint("website_id", "date", "device", "browser", "os", "source", name="uq_tr_ga4_device"),)


class TrBingDaily(Base):
    __tablename__ = "tr_daily_bing_metrics"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False)
    clicks = Column(Integer, nullable=False, default=0)
    impressions = Column(Integer, nullable=False, default=0)
    __table_args__ = (
        UniqueConstraint("website_id", "date", "source", name="uq_tr_bing_daily"),
        Index("ix_tr_bing_daily", "website_id", "date"),
    )


class TrBingQuery(Base):
    __tablename__ = "tr_bing_queries"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False)
    query = Column(String(500), nullable=False)
    clicks = Column(Integer, nullable=False, default=0)
    impressions = Column(Integer, nullable=False, default=0)
    avg_click_position = Column(Float)
    avg_impression_position = Column(Float)
    __table_args__ = (
        UniqueConstraint("website_id", "date", "query", "source", name="uq_tr_bing_query"),
        Index("ix_tr_bing_queries", "website_id", "date"),
    )


class TrBingPage(Base):
    __tablename__ = "tr_bing_pages"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False)
    page = Column(String(1000), nullable=False)
    clicks = Column(Integer, nullable=False, default=0)
    impressions = Column(Integer, nullable=False, default=0)
    avg_click_position = Column(Float)
    avg_impression_position = Column(Float)
    __table_args__ = (
        UniqueConstraint("website_id", "date", "page", "source", name="uq_tr_bing_page"),
        Index("ix_tr_bing_pages", "website_id", "date"),
    )


class TrYandexDaily(Base):
    __tablename__ = "tr_daily_yandex_metrics"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False)
    clicks = Column(Integer, nullable=False, default=0)
    impressions = Column(Integer, nullable=False, default=0)
    position = Column(Float)
    __table_args__ = (
        UniqueConstraint("website_id", "date", "source", name="uq_tr_yandex_daily"),
        Index("ix_tr_yandex_daily", "website_id", "date"),
    )


class TrYandexQuery(Base):
    __tablename__ = "tr_yandex_queries"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False)
    query = Column(String(500), nullable=False)
    clicks = Column(Integer, nullable=False, default=0)
    impressions = Column(Integer, nullable=False, default=0)
    avg_show_position = Column(Float)
    avg_click_position = Column(Float)
    __table_args__ = (
        UniqueConstraint("website_id", "date", "query", "source", name="uq_tr_yandex_query"),
        Index("ix_tr_yandex_queries", "website_id", "date"),
    )


class TrYandexHostSummary(Base):
    __tablename__ = "tr_yandex_host_summary"
    website_id = Column(Integer, ForeignKey("tr_websites.id"), primary_key=True)
    sqi = Column(Float)
    searchable_pages = Column(Integer, nullable=False, default=0)
    excluded_pages = Column(Integer, nullable=False, default=0)
    problems_json = Column(Text, nullable=False, default="{}")
    fetched_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class TrCloudflareDaily(Base):
    __tablename__ = "tr_daily_cloudflare_metrics"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    date = Column(DAY, nullable=False)
    source = Column(String(10), nullable=False)
    requests = Column(Integer)
    visits = Column(Integer)
    page_views = Column(Integer)
    bytes = Column(Integer)
    cached_requests = Column(Integer)
    cached_bytes = Column(Integer)
    threats = Column(Integer)
    sample_interval = Column(Float)  # adaptive sampling interval, provenance only
    __table_args__ = (
        UniqueConstraint("website_id", "date", "source", name="uq_tr_cloudflare_daily"),
        Index("ix_tr_cloudflare_daily", "website_id", "date"),
    )


class TrInsight(Base):
    __tablename__ = "tr_insights"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"))
    kind = Column(String(20), nullable=False)  # anomaly | trend | opportunity | correlation | summary
    title = Column(String(500), nullable=False)
    body = Column(Text, nullable=False)
    metric = Column(String(50))
    comparison = Column(String(50))
    figures = Column(Text)  # JSON supporting numbers
    confidence = Column(String(20))  # observed | likely | insufficient-data
    source = Column(String(10), nullable=False)  # ai | rules
    link = Column(String(1000))
    snapshot_ref = Column(String(300))
    severity = Column(String(10), nullable=False, default="low")
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)


class TrAlertRule(Base):
    __tablename__ = "tr_alert_rules"
    id = Column(Integer, primary_key=True)
    name = Column(String(300), nullable=False)
    website_id = Column(Integer, ForeignKey("tr_websites.id"))  # NULL = all websites
    metric = Column(String(50), nullable=False)  # clicks | impressions | position | sync_freshness | ...
    condition = Column(String(20), nullable=False)  # pct_drop | pct_rise | abs_change | stale_sync
    threshold = Column(Float, nullable=False)
    window_days = Column(Integer, nullable=False, default=7)
    severity = Column(String(10), nullable=False, default="warning")  # info | warning | critical
    enabled = Column(Integer, nullable=False, default=1)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class TrAlert(Base):
    __tablename__ = "tr_alerts"
    id = Column(Integer, primary_key=True)
    rule_id = Column(Integer, ForeignKey("tr_alert_rules.id"))
    website_id = Column(Integer, ForeignKey("tr_websites.id"))
    severity = Column(String(10), nullable=False)
    title = Column(String(500), nullable=False)
    detail = Column(Text)
    status = Column(String(15), nullable=False, default="open")  # open | acknowledged | resolved
    fingerprint = Column(String(64), nullable=False)
    notified_at = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    acknowledged_at = Column(DateTime)
    resolved_at = Column(DateTime)
    __table_args__ = (Index("ix_tr_alerts_status", "status", "created_at"),)


class TrContentIdea(Base):
    __tablename__ = "tr_content_ideas"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    kind = Column(String(20), nullable=False)  # page2 | low_ctr | rising | gap | bing
    priority = Column(String(10), nullable=False)  # high | medium | low
    title = Column(String(500), nullable=False)
    target_query = Column(String(500), nullable=False)
    impressions = Column(Integer, nullable=False)
    clicks = Column(Integer, nullable=False)
    position = Column(Float)
    evidence = Column(Text, nullable=False)
    link = Column(String(1000))
    source = Column(String(10), nullable=False)  # ai | rules
    snapshot_ref = Column(String(300))
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    __table_args__ = (Index("ix_tr_content_ideas_site", "website_id", "priority"),)


class TrIndexNowKey(Base):
    __tablename__ = "tr_indexnow_keys"
    website_id = Column(Integer, ForeignKey("tr_websites.id"), primary_key=True)
    key = Column(String(64), nullable=False)
    verified_at = Column(DateTime)
    checked_at = Column(DateTime)
    check_detail = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class TrIndexNowSubmission(Base):
    __tablename__ = "tr_indexnow_submissions"
    id = Column(Integer, primary_key=True)
    website_id = Column(Integer, ForeignKey("tr_websites.id"), nullable=False)
    endpoint = Column(String(300), nullable=False)
    trigger = Column(String(10), nullable=False, default="manual")  # manual | bulk | sitemap
    url_count = Column(Integer, nullable=False)
    status_code = Column(Integer)  # NULL = network error
    ok = Column(Integer, nullable=False, default=0)
    detail = Column(Text)
    sample_json = Column(Text)  # first 20 submitted URLs
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    __table_args__ = (Index("ix_tr_indexnow_sub", "website_id", "id"),)
