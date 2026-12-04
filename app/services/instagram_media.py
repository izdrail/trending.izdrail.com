"""Write Meta hashtag polls (signals from the instagram_hashtag provider) into ig_hashtags / ig_media_obs / ig_terms.
Idempotent. Captions never reach this layer: the collector reduces them to term counts first."""
from __future__ import annotations

from datetime import datetime
from typing import Dict

from sqlalchemy.orm import Session

from app.core.instagram import PROVIDER_HASHTAG
from app.db.models import IgHashtag, IgMediaObs, IgTerm, SignalRow
from app.providers.impl.instagram import parse_ts


def _ts(v):
    """Old stored rows may hold a bad timestamp: store NULL rather than fail every later sync."""
    try:
        return parse_ts(v) if v else None
    except (ValueError, TypeError):
        return None


def sync_media(db: Session) -> Dict[str, int]:
    made = {"hashtags": 0, "media_obs": 0, "terms": 0}
    rows = (db.query(SignalRow).filter(SignalRow.provider == PROVIDER_HASHTAG, SignalRow.metric_name == "sample_size")
            .order_by(SignalRow.captured_at).all())
    for r in rows:
        name = r.keyword.lstrip("#").lower()
        extra = r.extra or {}
        h = db.query(IgHashtag).filter(IgHashtag.name == name).first()
        if h is None:
            h = IgHashtag(name=name, ig_hashtag_id=extra.get("hashtag_id"), status="watchlist", topic_id=r.topic_id, first_seen_at=r.captured_at)
            db.add(h)
            db.flush()
            made["hashtags"] += 1
        h.last_polled_at = max(h.last_polled_at or r.captured_at, r.captured_at)
        have = {m for (m,) in db.query(IgMediaObs.ig_media_id).filter(IgMediaObs.hashtag_id == h.id, IgMediaObs.observed_at == r.captured_at)}
        for m in extra.get("media") or []:
            if m["id"] in have:
                continue
            have.add(m["id"])
            db.add(IgMediaObs(ig_media_id=m["id"], hashtag_id=h.id, media_type=m.get("type"), like_count=m.get("likes"),
                              comments_count=m.get("comments"), posted_at=_ts(m.get("posted_at")),
                              permalink=m.get("permalink"), observed_at=r.captured_at))
            made["media_obs"] += 1
        have_t = {(t, k) for t, k in db.query(IgTerm.term, IgTerm.kind).filter(IgTerm.hashtag_id == h.id, IgTerm.observed_at == r.captured_at)}
        for kind, bag in (("keyword", extra.get("keywords") or {}), ("hashtag", extra.get("hashtags") or {})):
            for term, cnt in bag.items():
                if (term, kind) not in have_t:
                    db.add(IgTerm(term=term, kind=kind, hashtag_id=h.id, observed_at=r.captured_at, count=int(cnt)))
                    made["terms"] += 1
        db.flush()
    db.commit()
    return made
