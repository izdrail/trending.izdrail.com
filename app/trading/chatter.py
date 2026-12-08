"""Read side of News & chatter: per-network posts with a sentiment rollup, and the merged, source-tagged news list."""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.db.models import TradingPost, TradingScrapeStatus
from app.trading import enrich, scrape

WINDOW = timedelta(days=7)


def _iso(d: Optional[datetime]) -> Optional[str]:
    return d.isoformat() + "Z" if d else None


def status(db: Session, symbol: str) -> Dict[str, dict]:
    rows = {r.network: r for r in db.query(TradingScrapeStatus).filter_by(symbol=symbol).all()}
    out = {}
    for n in scrape.NETWORKS:
        r = rows.get(n)
        if r is None:
            out[n] = {"state": "pending", "error": None, "lastOkAt": None}
        elif r.last_ok_at and not r.error:
            out[n] = {"state": "ok", "error": None, "lastOkAt": _iso(r.last_ok_at)}
        else:
            out[n] = {"state": "unavailable", "error": r.error, "lastOkAt": _iso(r.last_ok_at)}
    return out


def rollup(posts: List[TradingPost]) -> dict:
    if not posts:
        return {"count": 0, "avg": 0.0, "label": "neutral"}
    avg = round(sum(p.sentiment for p in posts) / len(posts), 3)
    return {"count": len(posts), "avg": avg, "label": enrich.label(avg)}


def _item(p: TradingPost) -> dict:
    return {"id": p.id, "network": p.network, "source": p.source, "url": p.url, "author": p.author, "text": p.text,
            "postedAt": _iso(p.posted_at), "sentiment": p.sentiment, "sentimentLabel": enrich.label(p.sentiment), "score": p.score}


def posts(db: Session, symbol: str, network: Optional[str], limit: int = 30) -> dict:
    since = datetime.utcnow() - WINDOW
    base = db.query(TradingPost).filter(TradingPost.symbol == symbol, TradingPost.fetched_at >= since)
    nets = [network] if network else list(scrape.NETWORKS)
    out = {}
    for n in nets:
        rows = (base.filter(TradingPost.network == n).order_by(TradingPost.posted_at.desc().nullslast(), TradingPost.id.desc()).limit(limit).all())
        out[n] = {"items": [_item(r) for r in rows], "sentiment": rollup(rows)}
    return {"symbol": symbol, "networks": out, "status": status(db, symbol), "windowDays": WINDOW.days,
            "note": "Scraped public posts are untrusted text. Sentiment is a lexicon score, not advice. Kept separate from ApeWisdom."}


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()[:120]


def merged_news(db: Session, symbol: str, company: str, alpaca_news: dict) -> dict:
    items: List[dict] = []
    for n in alpaca_news.get("items") or []:
        items.append({"title": n.get("title"), "source": "Alpaca news", "publisher": n.get("source"), "url": n.get("url"),
                      "publishedAt": n.get("publishedAt"), "kind": "news"})
    try:
        from app.services import news as svc
        q = company or symbol
        for n in svc.list_news(db, q, None, None, None, None, None, "latest", 8):
            items.append({"title": n.get("title"), "source": "Trending news", "publisher": (n.get("publishers") or [None])[0],
                          "url": n.get("url"), "publishedAt": n.get("published_at"), "kind": "news"})
    except Exception:  # noqa: BLE001
        pass
    since = datetime.utcnow() - WINDOW
    for p in (db.query(TradingPost).filter(TradingPost.symbol == symbol, TradingPost.fetched_at >= since)
              .order_by(TradingPost.posted_at.desc().nullslast()).limit(15).all()):
        first = (p.text or "").strip().splitlines()[0][:200] if p.text else ""
        items.append({"title": first, "source": p.source, "publisher": p.author, "url": p.url,
                      "publishedAt": _iso(p.posted_at), "kind": "post", "sentiment": p.sentiment})
    seen, out = set(), []
    for it in items:
        key = it["url"] or _norm(it["title"])
        k2 = _norm(it["title"])
        if not it["title"] or key in seen or (k2 and k2 in seen):
            continue
        seen.add(key)
        if k2:
            seen.add(k2)
        out.append(it)
    out.sort(key=lambda i: i.get("publishedAt") or "", reverse=True)
    return {"symbol": symbol, "provider": alpaca_news.get("provider"), "asOf": alpaca_news.get("asOf"), "items": out[:40],
            "sources": sorted({i["source"] for i in out})}
