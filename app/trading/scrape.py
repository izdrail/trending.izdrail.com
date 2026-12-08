"""News & chatter collector: per watchlist symbol, per network, sequential and capped. A failing or blocked network is
recorded as unavailable and skipped. Reddit uses the official OAuth API (app-only, read-only) when REDDIT_CLIENT_ID /
REDDIT_CLIENT_SECRET are set; the other networks go through the in-process Skraper CLI. Display data only, never orders."""
from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional
from urllib.parse import quote

import httpx
from sqlalchemy.orm import Session

from app.core.logging import logger
from app.db.models import TradingPost, TradingScrapeStatus
from app.trading import enrich, skraper, watchlist

INTERVAL_SECONDS = int(os.environ.get("TRADING_SCRAPE_INTERVAL", str(45 * 60)))
PER_TARGET_LIMIT = 25
PAUSE_S = 3.0
KEEP_DAYS = 30
NETWORKS = ("reddit", "twitter", "telegram", "youtube", "tiktok")
LABELS = {"reddit": "Reddit (official API)", "twitter": "X via Skraper", "telegram": "Telegram via Skraper",
          "youtube": "YouTube via Skraper", "tiktok": "TikTok via Skraper"}
UA = "trending.izdrail.com/1.0 (read-only research)"
_TOKEN = {"value": None, "exp": 0.0}


def _templates() -> Dict[str, str]:
    """Skraper path per network; {sym} is the ticker. Override with TRADING_SCRAPE_QUERIES (JSON)."""
    base = {"twitter": "/search?q=%24{sym}&f=live", "youtube": "/results?search_query={sym}+stock&sp=CAI%253D",
            "tiktok": "/tag/{symlow}"}
    try:
        base.update(json.loads(os.environ.get("TRADING_SCRAPE_QUERIES") or "{}"))
    except ValueError:
        pass
    return base


def _telegram_channels() -> List[str]:
    return [c.strip().lstrip("@") for c in (os.environ.get("TRADING_TELEGRAM_CHANNELS") or "").split(",") if c.strip()]


def _parse_time(v) -> Optional[datetime]:
    if v is None or v == "":
        return None
    try:
        if isinstance(v, (int, float)):
            return datetime.fromtimestamp(v / 1000 if v > 1e11 else v, tz=timezone.utc).replace(tzinfo=None)
        s = str(v)
        if s.replace(".", "", 1).isdigit():
            return _parse_time(float(s))
        return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc).replace(tzinfo=None)
    except (ValueError, OverflowError, OSError):
        return None


def _reddit_token(client: httpx.Client) -> Optional[str]:
    cid, secret = os.environ.get("REDDIT_CLIENT_ID"), os.environ.get("REDDIT_CLIENT_SECRET")
    if not cid or not secret:
        return None
    if _TOKEN["value"] and _TOKEN["exp"] > time.monotonic() + 60:
        return _TOKEN["value"]
    r = client.post("https://www.reddit.com/api/v1/access_token", data={"grant_type": "client_credentials"}, auth=(cid, secret),
                    headers={"User-Agent": UA})
    if r.status_code >= 400:
        raise skraper.SkraperError(f"reddit token {r.status_code}")
    j = r.json()
    _TOKEN["value"], _TOKEN["exp"] = j.get("access_token"), time.monotonic() + float(j.get("expires_in") or 3600)
    return _TOKEN["value"]


def fetch_reddit(symbol: str, client: Optional[httpx.Client] = None) -> List[dict]:
    own = client is None
    client = client or httpx.Client(timeout=20)
    try:
        tok = _reddit_token(client)
        if not tok:
            raise skraper.SkraperUnavailable("reddit credentials not configured")
        r = client.get("https://oauth.reddit.com/search", params={"q": f"${symbol} OR {symbol} stock", "sort": "new", "t": "week",
                                                                    "limit": PER_TARGET_LIMIT, "type": "link", "raw_json": 1},
                       headers={"Authorization": f"Bearer {tok}", "User-Agent": UA})
        if r.status_code >= 400:
            raise skraper.SkraperError(f"reddit {r.status_code}")
        out = []
        for c in (r.json().get("data") or {}).get("children", []):
            d = c.get("data") or {}
            out.append({"id": str(d.get("name") or d.get("id")), "text": f"{d.get('title') or ''}\n{d.get('selftext') or ''}".strip(),
                        "url": "https://www.reddit.com" + str(d.get("permalink") or ""), "author": d.get("author"),
                        "posted": d.get("created_utc"), "score": d.get("score")})
        return out
    finally:
        if own:
            client.close()


def fetch_skraper(network: str, symbol: str) -> List[dict]:
    if network == "telegram":
        chans = _telegram_channels()
        if not chans:
            raise skraper.SkraperUnavailable("no Telegram channels configured (TRADING_TELEGRAM_CHANNELS)")
        paths = [f"/{c}" for c in chans]
    else:
        tpl = _templates().get(network)
        if not tpl:
            raise skraper.SkraperUnavailable("no query template")
        paths = [tpl.replace("{sym}", quote(symbol)).replace("{symlow}", quote(symbol.lower()))]
    out: List[dict] = []
    for pth in paths:
        for x in skraper.run(network, pth, PER_TARGET_LIMIT):
            text = str(x.get("text") or "")
            if network == "telegram" and not _mentions(text, symbol):
                continue
            stats = x.get("statistics") or {}
            out.append({"id": str(x.get("id")), "text": text, "url": x.get("id") if str(x.get("id", "")).startswith("http") else None,
                        "author": None, "posted": x.get("publishedAt"), "score": stats.get("likes")})
    return out


def _mentions(text: str, symbol: str) -> bool:
    import re
    return bool(re.search(r"(?<![A-Za-z0-9])\$?" + re.escape(symbol) + r"(?![A-Za-z0-9])", text, re.I))


def store(db: Session, symbol: str, network: str, items: List[dict], now: Optional[datetime] = None) -> int:
    now = now or datetime.utcnow()
    n = 0
    for it in items[:PER_TARGET_LIMIT]:
        ext = str(it.get("id") or "")[:200]
        if not ext:
            continue
        if db.query(TradingPost.id).filter_by(symbol=symbol, network=network, external_id=ext).first():
            continue
        text = str(it.get("text") or "")[:1000]
        url = it.get("url")
        db.add(TradingPost(symbol=symbol, network=network, source=LABELS[network], external_id=ext,
                           url=url if isinstance(url, str) and url.startswith("https://") else None,
                           author=(str(it.get("author"))[:120] if it.get("author") else None), text=text,
                           posted_at=_parse_time(it.get("posted")), fetched_at=now, sentiment=enrich.sentiment(text),
                           score=it.get("score") if isinstance(it.get("score"), int) else None))
        n += 1
    db.commit()
    return n


def mark(db: Session, symbol: str, network: str, ok: bool, items: int = 0, error: Optional[str] = None,
         now: Optional[datetime] = None) -> None:
    now = now or datetime.utcnow()
    row = db.get(TradingScrapeStatus, (symbol, network)) or TradingScrapeStatus(symbol=symbol, network=network)
    row.last_try_at = now
    if ok:
        row.last_ok_at, row.items, row.error = now, items, None
    else:
        row.error = (error or "failed")[:200]
    db.merge(row)
    db.commit()


def scrape_symbol(session_factory: Callable, symbol: str, fetchers: Optional[Dict[str, Callable]] = None, pause: float = PAUSE_S) -> Dict[str, str]:
    """One symbol, all networks, sequential. Never raises: a failing network is recorded and skipped."""
    fetchers = fetchers or {"reddit": fetch_reddit, **{n: (lambda s, n=n: fetch_skraper(n, s)) for n in NETWORKS if n != "reddit"}}
    result: Dict[str, str] = {}
    for network in NETWORKS:
        try:
            items = fetchers[network](symbol)
            db = session_factory()
            try:
                store(db, symbol, network, items)
                mark(db, symbol, network, True, len(items))
            finally:
                db.close()
            result[network] = "ok"
        except Exception as e:  # noqa: BLE001
            msg = str(e) if isinstance(e, skraper.SkraperError) else type(e).__name__
            logger.warning("trading scrape %s/%s failed: %s", symbol, network, msg)
            db = session_factory()
            try:
                mark(db, symbol, network, False, error=msg)
            finally:
                db.close()
            result[network] = "unavailable"
        if pause:
            time.sleep(pause)
    return result


def prune(db: Session, now: Optional[datetime] = None) -> int:
    cut = (now or datetime.utcnow()) - timedelta(days=KEEP_DAYS)
    n = db.query(TradingPost).filter(TradingPost.fetched_at < cut).delete()
    db.commit()
    return n


def collect_once(session_factory: Callable) -> None:
    db = session_factory()
    try:
        syms = watchlist.symbols(db)
        prune(db)
    finally:
        db.close()
    for sym in syms:
        scrape_symbol(session_factory, sym)


def start_loop(session_factory: Callable, interval: int = INTERVAL_SECONDS) -> "asyncio.Task":
    async def loop():
        await asyncio.sleep(90)  # let boot and the 15-minute ApeWisdom tick go first
        while True:
            try:
                await asyncio.to_thread(collect_once, session_factory)
            except Exception as e:  # noqa: BLE001
                logger.warning("trading scrape loop failed: %s", type(e).__name__)
            await asyncio.sleep(interval)
    return asyncio.create_task(loop())
