"""Provider data contract. FROZEN: lanes B-E code against these shapes (see docs/api-contract.md)."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class MetricType(str, Enum):
    MEASURED = "measured"  # real platform metric (views, points, uses)
    INDEX = "index"        # relative index supplied by a source (Google Trends 0-100)
    ESTIMATE = "estimate"  # bucketed/approximate figure from a source ("500+")
    DERIVED = "derived"    # computed by us (growth, momentum, anomaly score)


class Signal(BaseModel):
    """One observation of one metric for one keyword at one time."""
    provider: str
    keyword: str
    metric_name: str = Field(..., description="e.g. search_volume_bucket, pageviews, points, uses, rank")
    metric_type: MetricType
    value: Optional[float] = None
    captured_at: datetime = Field(..., description="UTC, when the metric applies")
    geo: Optional[str] = Field(None, description="ISO-3166 alpha-2 or None for worldwide")
    category: Optional[str] = Field(None, description="one of app.core.categories.CATEGORIES slugs")
    source_url: Optional[str] = None
    extra: Dict[str, Any] = Field(default_factory=dict)


class Article(BaseModel):
    provider: str
    url: str
    title: str
    source: Optional[str] = Field(None, description="publisher name, shown as attribution")
    published_at: Optional[datetime] = None
    keyword: Optional[str] = None
    country: Optional[str] = None
    language: Optional[str] = None
    category: Optional[str] = None
    summary: Optional[str] = Field(None, description="short snippet only, never full article bodies")
    extra: Dict[str, Any] = Field(default_factory=dict)


class Question(BaseModel):
    provider: str
    text: str
    keyword: Optional[str] = None
    source_url: Optional[str] = None
    captured_at: datetime
    extra: Dict[str, Any] = Field(default_factory=dict)


class Video(BaseModel):
    provider: str
    video_id: str
    title: str
    url: str
    channel: Optional[str] = None
    published_at: Optional[datetime] = None
    views: Optional[int] = None
    likes: Optional[int] = None
    keyword: Optional[str] = None
    geo: Optional[str] = None
    category: Optional[str] = None
    captured_at: Optional[datetime] = None


class CollectionResult(BaseModel):
    signals: List[Signal] = Field(default_factory=list)
    articles: List[Article] = Field(default_factory=list)
    questions: List[Question] = Field(default_factory=list)
    videos: List[Video] = Field(default_factory=list)

    @property
    def item_count(self) -> int:
        return len(self.signals) + len(self.articles) + len(self.questions) + len(self.videos)
