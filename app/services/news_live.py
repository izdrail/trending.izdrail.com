"""Live keyword news search.

The stored table only holds what the scheduled providers collected. When someone searches a keyword and we hold
fewer than LIVE_MIN_STORED matching rows, fetch that keyword live from Google News RSS search and GDELT, save the new
links (titles, URLs and publisher only) with the keyword set, then answer from the table as usual.

Guards: results are cached per (keyword, geo) for CACHE_TTL seconds, live fetches are rate limited per process, and
GDELT is skipped when it was called less than GDELT_GAP seconds ago (it 429s datacenter IPs)."""
from __future__ import annotations

import asyncio
import threading
import time
from typing import Dict, List, Optional, Tuple

from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app.core.logging import logger
from app.db.models import ArticleRow
from app.db.repository import save_result
from app.providers.base import CollectContext
from app.providers.dto import CollectionResult
from app.providers.http import HttpClient
from app.services.topics import normalize_keyword

LIVE_MIN_STORED = 10
CACHE_TTL = 15 * 60
RATE_MAX = 12            # live fetches
RATE_WINDOW = 60.0       # per this many seconds, whole process
GDELT_GAP = 5.5
SOURCE_TIMEOUT = 14.0
MAX_KEYWORD_LEN = 120

_lock = threading.Lock()
_cache: Dict[Tuple[str, str], Tuple[float, dict]] = {}
_calls: List[float] = []
_last_gdelt = [0.0]


class RateLimited(Exception):
    def __init__(self, retry_after: int):
        super().__init__(f"live news search is rate limited, retry in {retry_after}s")
        self.retry_after = retry_after


def reset_state() -> None:
    with _lock:
        _cache.clear()
        _calls.clear()
        _last_gdelt[0] = 0.0


def clean_keyword(q: Optional[str]) -> str:
    return " ".join((q or "").split())[:MAX_KEYWORD_LEN]


def stored_count(db: Session, q: str) -> int:
    like = f"%{q.lower()}%"
    return (db.query(func.count(ArticleRow.id))
            .filter(or_(func.lower(ArticleRow.title).like(like), func.lower(ArticleRow.keyword).like(like))).scalar() or 0)


def make_client() -> HttpClient:  # tests replace this with a mock transport
    return HttpClient(timeout=10.0, retries=1, backoff=0.5)


def _take_slot(now: float) -> None:
    with _lock:
        _calls[:] = [t for t in _calls if now - t < RATE_WINDOW]
        if len(_calls) >= RATE_MAX:
            raise RateLimited(max(1, int(RATE_WINDOW - (now - _calls[0])) + 1))
        _calls.append(now)


async def _fetch(q: str, geo: str) -> Tuple[CollectionResult, Dict[str, str]]:
    from app.providers.impl.gdelt import GdeltProvider
    from app.providers.impl.google_news import GoogleNewsProvider
    client = make_client()
    ctx = CollectContext(http=client, geos=[geo], keywords=[q])
    status: Dict[str, str] = {}
    out = CollectionResult()

    async def google():
        return await asyncio.wait_for(GoogleNewsProvider().search(ctx, q, geo), SOURCE_TIMEOUT)

    async def gdelt():
        return await asyncio.wait_for(GdeltProvider().lookup_articles(ctx, q), SOURCE_TIMEOUT)

    jobs = {"google_news": google()}
    now = time.monotonic()
    with _lock:
        gdelt_ok = now - _last_gdelt[0] >= GDELT_GAP
        if gdelt_ok:
            _last_gdelt[0] = now
    if gdelt_ok:
        jobs["gdelt"] = gdelt()
    else:
        status["gdelt"] = "skipped (called moments ago)"
    try:
        results = await asyncio.gather(*jobs.values(), return_exceptions=True)
    finally:
        await client.aclose()
    for name, res in zip(jobs, results):
        if isinstance(res, BaseException):
            status[name] = f"error: {type(res).__name__}"
            logger.warning("live news search %s failed for %r: %s", name, q, res)
        else:
            status[name] = f"ok ({len(res.articles)})"
            out.articles += res.articles
    return out, status


def live_search(db: Session, q: str, geo: Optional[str] = None, force: bool = False) -> dict:
    """Fetch and store live results when stored hits are few (or force). Returns a small report for meta.live."""
    kw = clean_keyword(q)
    g = (geo or "US").upper()
    if g == "WW":
        g = "US"
    if not normalize_keyword(kw):
        return {"ran": False, "reason": "empty keyword"}
    stored = stored_count(db, kw)
    if stored >= LIVE_MIN_STORED and not force:
        return {"ran": False, "reason": "enough stored results", "stored": stored}
    key = (normalize_keyword(kw), g)
    now = time.monotonic()
    with _lock:
        hit = _cache.get(key)
    if hit and now - hit[0] < CACHE_TTL:
        return {**hit[1], "cached": True, "stored": stored}
    _take_slot(now)
    result, status = asyncio.run(_fetch(kw, g))
    counts = save_result(db, result)
    # a link we already stored for another keyword is not re-keyed; make sure rows for this search carry the keyword
    urls = [a.url for a in result.articles]
    if urls:
        for i in range(0, len(urls), 500):
            (db.query(ArticleRow).filter(ArticleRow.url.in_(urls[i:i + 500]), ArticleRow.keyword.is_(None))
             .update({ArticleRow.keyword: kw}, synchronize_session=False))
    db.commit()
    report = {"ran": True, "keyword": kw, "geo": g, "fetched": len(result.articles), "new": counts["articles"],
              "sources": status, "cached": False}
    ok = any(v.startswith("ok") for v in status.values())
    if ok:  # do not cache a total failure, the next search should try again
        with _lock:
            _cache[key] = (now, {k: v for k, v in report.items() if k != "cached"})
            if len(_cache) > 500:
                for k in sorted(_cache, key=lambda k: _cache[k][0])[:100]:
                    _cache.pop(k, None)
    return {**report, "stored": stored}
