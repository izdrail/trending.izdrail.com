"""Keyword normalisation and canonical topic lookup (duplicate-topic detection, lane A)."""
import re
import unicodedata
from datetime import datetime
from typing import Optional

from sqlalchemy.orm import Session

from app.db.models import Topic, TopicAlias

_WS = re.compile(r"\s+")
_EDGE = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)


def normalize_keyword(keyword: str) -> str:
    k = unicodedata.normalize("NFKC", keyword or "").strip().lower()
    k = _WS.sub(" ", k)
    return _EDGE.sub("", k)


def slugify(keyword: str) -> str:
    return re.sub(r"[^\w]+", "-", normalize_keyword(keyword), flags=re.UNICODE).strip("-")[:190]


def get_or_create_topic(db: Session, keyword: str, category: Optional[str] = None, now: Optional[datetime] = None) -> Topic:
    now = now or datetime.utcnow()
    norm = normalize_keyword(keyword)
    if not norm:
        raise ValueError("empty keyword")
    if not category:
        from app.services.categorize import infer_category
        category = infer_category(keyword)
    alias = db.query(TopicAlias).filter(TopicAlias.alias == norm).first()
    topic = db.get(Topic, alias.topic_id) if alias else None
    if topic is None:
        topic = db.query(Topic).filter(Topic.slug == slugify(norm)).first()
    if topic is None:
        topic = Topic(slug=slugify(norm), name=keyword.strip(), category=category, first_seen_at=now, last_seen_at=now)
        db.add(topic)
        db.flush()
    if alias is None:
        db.add(TopicAlias(topic_id=topic.id, alias=norm))
        db.flush()
    if category and not topic.category:
        topic.category = category
    if now > topic.last_seen_at:
        topic.last_seen_at = now
    return topic


def backfill_categories(db: Session, limit: int = 2000) -> int:
    """Give already stored uncategorised topics an inferred category (deterministic, whole-word rules)."""
    from app.services.categorize import infer_category
    n = 0
    for t in db.query(Topic).filter(Topic.category.is_(None)).order_by(Topic.last_seen_at.desc()).limit(limit):
        c = infer_category(t.name)
        if c:
            t.category = c
            n += 1
    db.commit()
    return n
