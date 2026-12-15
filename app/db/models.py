"""Trend intelligence tables (new). Legacy tables stay in legacy_models.py."""
from datetime import datetime

from sqlalchemy import (JSON, Column, DateTime, Float, ForeignKey, Index, Integer, String, Text,
                        UniqueConstraint, text)

from app.db.session import Base


class Topic(Base):
    __tablename__ = "topics"
    id = Column(Integer, primary_key=True)
    slug = Column(String(200), nullable=False, unique=True)
    name = Column(String(300), nullable=False)
    category = Column(String(50), index=True)
    first_seen_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    last_seen_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)


class TopicAlias(Base):
    __tablename__ = "topic_aliases"
    id = Column(Integer, primary_key=True)
    topic_id = Column(Integer, ForeignKey("topics.id"), nullable=False, index=True)
    alias = Column(String(300), nullable=False, unique=True)


class SignalRow(Base):
    __tablename__ = "signals"
    id = Column(Integer, primary_key=True)
    dedupe_key = Column(String(64), nullable=False, unique=True)
    provider = Column(String(50), nullable=False)
    topic_id = Column(Integer, ForeignKey("topics.id"), nullable=False)
    keyword = Column(String(300), nullable=False)
    geo = Column(String(10))
    category = Column(String(50))
    metric_name = Column(String(80), nullable=False)
    metric_type = Column(String(20), nullable=False)
    value = Column(Float)
    captured_at = Column(DateTime, nullable=False)
    fetched_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    source_url = Column(Text)
    extra = Column(JSON)
    __table_args__ = (
        Index("ix_signals_topic_time", "topic_id", "captured_at"),
        Index("ix_signals_provider_time", "provider", "captured_at"),
        Index("ix_signals_geo_time", "geo", "captured_at"),
        Index("ix_signals_metric_time", "metric_name", "captured_at"),
    )


class Snapshot(Base):
    """Rollup of signals per topic/provider/metric/period bucket (written by the scoring job)."""
    __tablename__ = "snapshots"
    id = Column(Integer, primary_key=True)
    topic_id = Column(Integer, ForeignKey("topics.id"), nullable=False)
    provider = Column(String(50), nullable=False)
    metric_name = Column(String(80), nullable=False)
    geo = Column(String(10), nullable=False, default="")
    period = Column(String(10), nullable=False)  # hour | day
    bucket_start = Column(DateTime, nullable=False)
    avg_value = Column(Float)
    max_value = Column(Float)
    samples = Column(Integer, default=0)
    __table_args__ = (
        UniqueConstraint("topic_id", "provider", "metric_name", "geo", "period", "bucket_start", name="uq_snapshot"),
        Index("ix_snapshots_topic_period", "topic_id", "period", "bucket_start"),
    )


class ArticleRow(Base):
    __tablename__ = "articles"
    id = Column(Integer, primary_key=True)
    url = Column(String(1000), nullable=False, unique=True)
    provider = Column(String(50), nullable=False)
    title = Column(Text, nullable=False)
    source = Column(String(200))
    published_at = Column(DateTime, index=True)
    topic_id = Column(Integer, ForeignKey("topics.id"), index=True)
    keyword = Column(String(300), index=True)
    country = Column(String(10), index=True)
    language = Column(String(10))
    category = Column(String(50), index=True)
    summary = Column(Text)
    cluster_key = Column(String(64), index=True)
    fetched_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    extra = Column(JSON)


class ShortsProjectRow(Base):
    """Link between a Trending news article (or a manual brief) and a project in the Shorts app.
    The Shorts app owns generation; this row preserves the news relationship and mirrors status."""
    __tablename__ = "shorts_projects"
    id = Column(Integer, primary_key=True)
    article_id = Column(Integer, ForeignKey("articles.id"), index=True)  # NULL for manual shorts
    remote_project_id = Column(String(64), unique=True, index=True)  # NULL until the Shorts app answers
    creation_key = Column(String(36))
    creation_request = Column(JSON)  # cleared once the remote creation receipt is persisted
    title = Column(Text, nullable=False)
    headline = Column(Text)
    description = Column(Text)
    source_url = Column(String(1000))
    source_name = Column(String(200))
    published_at = Column(String(40))
    voice = Column(String(120), default="")
    status = Column(String(20), nullable=False, default="queued", index=True)
    stage = Column(String(20), default="")
    progress = Column(Float, default=0)
    has_video = Column(Integer, default=0)
    error = Column(Text, default="")
    # Observation metadata, not authoritative engine state. Nullable for pre-v11 rows.
    mirror_checked_at = Column(DateTime)
    mirror_sequence = Column(Integer)
    readiness = Column(String(20))
    output_version = Column(String(12))
    thumbnail_ready = Column(Integer)
    generated_at = Column(DateTime)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    __table_args__ = (
        Index("uq_shorts_creation_key", "creation_key", unique=True, sqlite_where=text("creation_key IS NOT NULL")),
        # one active short per article (race-safe duplicate prevention); failed/cancelled frees the slot
        Index("uq_shorts_active_article", "article_id", unique=True,
              sqlite_where=text("article_id IS NOT NULL AND status IN ('creating','queued','preparing','ready','rendering')")),
    )


class QuestionRow(Base):
    __tablename__ = "questions"
    id = Column(Integer, primary_key=True)
    dedupe_key = Column(String(64), nullable=False, unique=True)
    provider = Column(String(50), nullable=False)
    text = Column(Text, nullable=False)
    topic_id = Column(Integer, ForeignKey("topics.id"), index=True)
    keyword = Column(String(300), index=True)
    source_url = Column(Text)
    captured_at = Column(DateTime, nullable=False, index=True)
    extra = Column(JSON)


class VideoRow(Base):
    __tablename__ = "videos"
    id = Column(Integer, primary_key=True)
    video_id = Column(String(64), nullable=False)
    provider = Column(String(50), nullable=False)
    title = Column(Text, nullable=False)
    url = Column(String(500), nullable=False)
    channel = Column(String(200))
    published_at = Column(DateTime)
    views = Column(Integer)
    likes = Column(Integer)
    topic_id = Column(Integer, ForeignKey("topics.id"), index=True)
    keyword = Column(String(300), index=True)
    geo = Column(String(10))
    category = Column(String(50))
    captured_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    __table_args__ = (UniqueConstraint("provider", "video_id", "captured_at", name="uq_video_obs"),)


class ProviderRun(Base):
    __tablename__ = "provider_runs"
    id = Column(Integer, primary_key=True)
    provider = Column(String(50), nullable=False)
    started_at = Column(DateTime, nullable=False)
    finished_at = Column(DateTime)
    status = Column(String(20), nullable=False)  # running | ok | failed
    items = Column(Integer, default=0)
    error = Column(Text)
    duration_ms = Column(Integer)
    __table_args__ = (Index("ix_provider_runs_provider_time", "provider", "started_at"),)


class AIInsight(Base):
    __tablename__ = "ai_insights"
    id = Column(Integer, primary_key=True)
    kind = Column(String(40), nullable=False)       # analysis | content | discovery
    subject = Column(String(300), nullable=False)   # keyword / topic slug / "global"
    payload = Column(JSON, nullable=False)
    source_refs = Column(JSON)                      # ids/urls of rows the answer is grounded in
    model = Column(String(100))
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    expires_at = Column(DateTime)
    __table_args__ = (Index("ix_ai_insights_kind_subject", "kind", "subject", "created_at"),)


# ---- Instagram trend intelligence (U1). Time series live in signals/snapshots; these hold what signals cannot. ----
# No caption text and no usernames are stored (hashtag media hides usernames; captions are used transiently).

class IgHashtag(Base):
    __tablename__ = "ig_hashtags"
    id = Column(Integer, primary_key=True)
    name = Column(String(150), nullable=False, unique=True)       # lowercase, no '#'
    ig_hashtag_id = Column(String(40), unique=True)               # Graph API id, static and global
    status = Column(String(12), nullable=False, default="candidate")  # watchlist | candidate | retired
    topic_id = Column(Integer, ForeignKey("topics.id"), index=True)
    first_seen_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    promoted_at = Column(DateTime)
    last_polled_at = Column(DateTime)
    __table_args__ = (Index("ix_ig_hashtags_status", "status"),)


class IgMediaObs(Base):
    """One observation of one sampled public post (re-observed over time, so like/comment velocity is measurable)."""
    __tablename__ = "ig_media_obs"
    id = Column(Integer, primary_key=True)
    ig_media_id = Column(String(40), nullable=False)
    hashtag_id = Column(Integer, ForeignKey("ig_hashtags.id"), nullable=False)
    media_type = Column(String(20))                               # VIDEO | IMAGE | CAROUSEL_ALBUM
    like_count = Column(Integer)                                  # null when the owner hides likes
    comments_count = Column(Integer)
    posted_at = Column(DateTime)
    permalink = Column(String(500))
    observed_at = Column(DateTime, nullable=False)                # bucketed to the poll hour
    __table_args__ = (
        UniqueConstraint("ig_media_id", "hashtag_id", "observed_at", name="uq_ig_media_obs"),
        Index("ix_ig_media_obs_hashtag_time", "hashtag_id", "observed_at"),
    )


class IgAudio(Base):
    __tablename__ = "ig_audio"
    id = Column(Integer, primary_key=True)
    ig_audio_id = Column(String(60), nullable=False, unique=True)
    title = Column(String(300))
    artist = Column(String(300))
    audio_type = Column(String(20), nullable=False)               # music | original_sound | unknown (third-party sources)
    topic_id = Column(Integer, ForeignKey("topics.id"), index=True)
    first_seen_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class IgAudioRankObs(Base):
    """Position in Instagram's trending-audio list at a poll time. Usage counts are not exposed by the API."""
    __tablename__ = "ig_audio_rank_obs"
    id = Column(Integer, primary_key=True)
    audio_id = Column(Integer, ForeignKey("ig_audio.id"), nullable=False)
    audio_type = Column(String(20), nullable=False)
    rank = Column(Integer, nullable=False)                        # 1 is best
    observed_at = Column(DateTime, nullable=False)
    source = Column(String(12), nullable=False, default="meta")   # meta | kabo: sources are never merged silently
    __table_args__ = (
        UniqueConstraint("audio_id", "audio_type", "source", "observed_at", name="uq_ig_audio_rank_obs"),
        Index("ix_ig_audio_rank_time", "audio_id", "observed_at"),
    )


class IgTerm(Base):
    """Keyword/hashtag co-occurrence extracted from sampled captions (the text itself is not kept)."""
    __tablename__ = "ig_terms"
    id = Column(Integer, primary_key=True)
    term = Column(String(150), nullable=False)
    kind = Column(String(10), nullable=False)                     # keyword | hashtag
    hashtag_id = Column(Integer, ForeignKey("ig_hashtags.id"), nullable=False)
    observed_at = Column(DateTime, nullable=False)
    count = Column(Integer, nullable=False, default=1)
    __table_args__ = (
        UniqueConstraint("term", "kind", "hashtag_id", "observed_at", name="uq_ig_term"),
        Index("ix_ig_terms_term_time", "term", "observed_at"),
    )


# ---- Watchlist & alerts (#83). In-app only: nothing is emailed or sent outbound. ----

class WatchlistKeyword(Base):
    __tablename__ = "watchlist_keywords"
    id = Column(Integer, primary_key=True)
    keyword = Column(String(200), nullable=False, unique=True)
    slug = Column(String(200), nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class Alert(Base):
    __tablename__ = "alerts"
    id = Column(Integer, primary_key=True)
    dedupe_key = Column(String(300), nullable=False, unique=True)  # kind:slug:YYYY-MM-DD, one alert per topic per day
    kind = Column(String(40), nullable=False)       # spike
    keyword = Column(String(200), nullable=False)
    slug = Column(String(200), nullable=False, index=True)
    message = Column(Text, nullable=False)
    zscore = Column(Float)
    growth_pct = Column(Float)
    read = Column(Integer, default=0, nullable=False)  # 0 unread, 1 read
    detected_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    __table_args__ = (Index("ix_alerts_detected", "detected_at"),)


class TradingSocialSnapshot(Base):
    """One ApeWisdom snapshot (all tracked forums) every ~15 minutes, JSON rows. Trading section, issue #90."""
    __tablename__ = "trading_social_snapshots"
    at = Column(DateTime, primary_key=True)
    payload = Column(Text, nullable=False)


class TradingWatchlist(Base):
    """Symbols the Trading panel tracks (chart + forum mention history). Collector pages ApeWisdom until each is found."""
    __tablename__ = "trading_watchlist"
    symbol = Column(String(10), primary_key=True)
    added_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class TradingPost(Base):
    """One scraped/forum post about a watchlist symbol. `source` is always set (never merged silently with ApeWisdom). Untrusted text."""
    __tablename__ = "trading_posts"
    id = Column(Integer, primary_key=True)
    symbol = Column(String(10), nullable=False)
    network = Column(String(20), nullable=False)     # reddit, twitter, telegram, youtube, tiktok
    source = Column(String(40), nullable=False)      # human label, e.g. "Reddit (official API)" or "X via Skraper"
    external_id = Column(String(200), nullable=False)
    url = Column(String(600))
    author = Column(String(120))
    text = Column(Text, nullable=False, default="")
    posted_at = Column(DateTime)
    fetched_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    sentiment = Column(Float, nullable=False, default=0.0)
    score = Column(Integer)                           # likes / upvotes when the network gives one
    __table_args__ = (UniqueConstraint("symbol", "network", "external_id", name="uq_trading_post"),
                      Index("ix_trading_posts_sym_net", "symbol", "network", "posted_at"))


class TradingScrapeStatus(Base):
    """Per (symbol, network): last attempt, so a blocked network shows as unavailable instead of silently empty."""
    __tablename__ = "trading_scrape_status"
    symbol = Column(String(10), primary_key=True)
    network = Column(String(20), primary_key=True)
    last_try_at = Column(DateTime)
    last_ok_at = Column(DateTime)
    items = Column(Integer, default=0)
    error = Column(String(200))
