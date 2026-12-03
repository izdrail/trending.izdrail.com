"""Trend intelligence tables (new). Legacy tables stay in legacy_models.py."""
from datetime import datetime

from sqlalchemy import (JSON, Column, DateTime, Float, ForeignKey, Index, Integer, String, Text,
                        UniqueConstraint)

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
