"""Tracked keyword set: what keyword-scoped providers (gdelt, trendspy, google news search) refresh.

Sources, in priority order: TRACKED_KEYWORDS env (comma separated seeds), then the current top ranked topics from
what other providers already collected (so tracking follows what is actually trending). Capped; deduped case-insensitively.
"""
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.services import trends_query as tq

DEFAULT_LIMIT = 15


def tracked_keywords(db: Session, env: Optional[Dict[str, str]] = None, limit: int = DEFAULT_LIMIT) -> List[str]:
    env = env or {}
    out: List[str] = []
    seen = set()

    def add(k: str) -> None:
        k = (k or "").strip()
        if k and k.lower() not in seen and len(k) <= 80:
            seen.add(k.lower())
            out.append(k)

    for k in env.get("TRACKED_KEYWORDS", "").split(","):
        add(k)
    try:
        from app.db.models import WatchlistKeyword
        for (k,) in db.query(WatchlistKeyword.keyword).all():
            add(k)
    except Exception:
        pass
    try:
        for i in tq.ranked_topics(db, "7d", None, None, "trending", limit):
            add(i["topic"])
    except Exception:
        pass
    return out[:limit]
