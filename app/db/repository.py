"""Persistence of provider output with duplicate protection (lane A)."""
import hashlib
from datetime import datetime
from typing import Dict, Iterable, List

from sqlalchemy.orm import Session

from app.db.models import ArticleRow, QuestionRow, SignalRow, VideoRow
from app.providers.dto import Article, CollectionResult, Question, Signal, Video
from app.services.topics import get_or_create_topic, normalize_keyword


def _h(*parts) -> str:
    return hashlib.sha1("|".join("" if p is None else str(p) for p in parts).encode()).hexdigest()


def signal_key(s: Signal) -> str:
    return _h(s.provider, normalize_keyword(s.keyword), s.geo, s.metric_name, s.captured_at.isoformat())


def question_key(q: Question) -> str:
    return _h(q.provider, normalize_keyword(q.text), q.captured_at.date().isoformat())


def _existing(db: Session, model, column, keys: List[str]) -> set:
    found = set()
    for i in range(0, len(keys), 500):
        chunk = keys[i:i + 500]
        found.update(r[0] for r in db.query(column).filter(column.in_(chunk)))
    return found


def save_result(db: Session, result: CollectionResult) -> Dict[str, int]:
    """Insert new rows only. Returns inserted counts per kind."""
    counts = {"signals": 0, "articles": 0, "questions": 0, "videos": 0}
    now = datetime.utcnow()

    sig_keys = {signal_key(s): s for s in result.signals}
    have = _existing(db, SignalRow, SignalRow.dedupe_key, list(sig_keys))
    for key, s in sig_keys.items():
        if key in have:
            continue
        topic = get_or_create_topic(db, s.keyword, s.category, s.captured_at)
        db.add(SignalRow(dedupe_key=key, provider=s.provider, topic_id=topic.id, keyword=s.keyword, geo=s.geo,
                         category=s.category, metric_name=s.metric_name, metric_type=s.metric_type.value,
                         value=s.value, captured_at=s.captured_at, source_url=s.source_url, extra=s.extra))
        counts["signals"] += 1

    urls = {a.url: a for a in result.articles}
    have_urls = _existing(db, ArticleRow, ArticleRow.url, list(urls))
    for url, a in urls.items():
        if url in have_urls:
            continue
        topic_id = get_or_create_topic(db, a.keyword, a.category).id if a.keyword and normalize_keyword(a.keyword) else None
        db.add(ArticleRow(url=url, provider=a.provider, title=a.title, source=a.source, published_at=a.published_at,
                          topic_id=topic_id, keyword=a.keyword, country=a.country, language=a.language,
                          category=a.category, summary=a.summary,
                          cluster_key=_h(normalize_keyword(a.title)[:80]), extra=a.extra))
        counts["articles"] += 1

    qs = {question_key(q): q for q in result.questions}
    have_q = _existing(db, QuestionRow, QuestionRow.dedupe_key, list(qs))
    for key, q in qs.items():
        if key in have_q:
            continue
        topic_id = get_or_create_topic(db, q.keyword).id if q.keyword and normalize_keyword(q.keyword) else None
        db.add(QuestionRow(dedupe_key=key, provider=q.provider, text=q.text, topic_id=topic_id, keyword=q.keyword,
                           source_url=q.source_url, captured_at=q.captured_at, extra=q.extra))
        counts["questions"] += 1

    seen_videos = set()
    for v in result.videos:
        cap = (v.captured_at or now).replace(minute=0, second=0, microsecond=0)
        vkey = (v.provider, v.video_id, cap)
        if vkey in seen_videos:  # same video in several geos' charts within one batch
            continue
        seen_videos.add(vkey)
        if db.query(VideoRow.id).filter_by(provider=v.provider, video_id=v.video_id, captured_at=cap).first():
            continue
        topic_id = get_or_create_topic(db, v.keyword, v.category).id if v.keyword and normalize_keyword(v.keyword) else None
        db.add(VideoRow(video_id=v.video_id, provider=v.provider, title=v.title, url=v.url, channel=v.channel,
                        published_at=v.published_at, views=v.views, likes=v.likes, topic_id=topic_id,
                        keyword=v.keyword, geo=v.geo, category=v.category, captured_at=cap))
        counts["videos"] += 1

    db.commit()
    return counts
