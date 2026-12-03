"""Google News provider (lane B): RSS topic feeds per geo plus keyword searches.
Links, titles and publisher attribution only. No article bodies are fetched or stored."""
from __future__ import annotations

from typing import Dict, List, Optional
from urllib.parse import quote

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import Article, CollectionResult
from app.providers.registry import register
from app.services.news_utils import decode_google_news_url, parse_news_rss

BASE = "https://news.google.com/rss"
#: Google News topic -> our category slug (None = no matching category)
TOPICS: Dict[str, Optional[str]] = {
    "TECHNOLOGY": "technology", "BUSINESS": "business", "ENTERTAINMENT": "entertainment",
    "SPORTS": "sports", "SCIENCE": "science", "HEALTH": "health", "WORLD": None, "NATION": "politics",
}
LANG = {"GB": "en-GB", "US": "en-US", "CA": "en-CA", "AU": "en-AU", "IN": "en-IN", "IE": "en-IE", "DE": "de",
        "FR": "fr", "ES": "es-419", "IT": "it", "BR": "pt-BR", "RO": "ro"}


def edition(geo: str) -> Dict[str, str]:
    hl = LANG.get(geo, "en-US")
    return {"hl": hl, "gl": geo, "ceid": f"{geo}:{hl.split('-')[0]}"}


def feed_url(kind: str, geo: str, topic: Optional[str] = None, query: Optional[str] = None, when: Optional[str] = None) -> str:
    q = "&".join(f"{k}={quote(v)}" for k, v in edition(geo).items())
    if kind == "topic":
        return f"{BASE}/headlines/section/topic/{topic}?{q}"
    if kind == "search":
        term = query + (f" when:{when}" if when else "")
        return f"{BASE}/search?q={quote(term)}&{q}"
    return f"{BASE}?{q}"


def to_articles(provider: str, items: List[dict], geo: str, category: Optional[str], keyword: Optional[str]) -> List[Article]:
    lang = edition(geo)["hl"].split("-")[0]
    out = []
    for it in items:
        members = [{"title": it["title"], "url": it["url"], "source": it["source"], "published_at": it["published_at"]}] + \
                  [{**r, "published_at": it["published_at"]} for r in it["related"]]
        story_head = it["title"]
        for m in members:
            out.append(Article(provider=provider, url=decode_google_news_url(m["url"]), title=m["title"], source=m["source"],
                               published_at=m["published_at"], keyword=keyword, country=geo, language=lang, category=category,
                               extra={"story": story_head, "via": "google_news_rss"}))
    return out


@register
class GoogleNewsProvider(Provider):
    name = "google_news"
    display_name = "Google News"
    capabilities = Capabilities(news=True, geo=True, categories=True)
    default_interval_minutes = 30
    terms_note = "Google News RSS: links, titles and publisher attribution only; no article bodies stored."
    max_keywords_per_run = 8

    async def _fetch(self, ctx, url: str, geo: str, category: Optional[str], keyword: Optional[str]) -> List[Article]:
        return to_articles(self.name, parse_news_rss(await ctx.http.get_text(url)), geo, category, keyword)

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        res, errors, ok = CollectionResult(), [], 0
        jobs = []
        for geo in ctx.geos:
            jobs.append((feed_url("top", geo), geo, None, None))
            for topic, cat in TOPICS.items():
                jobs.append((feed_url("topic", geo, topic=topic), geo, cat, None))
        for kw in ctx.keywords[: self.max_keywords_per_run]:
            jobs.append((feed_url("search", ctx.geos[0] if ctx.geos else "US", query=kw, when="7d"), ctx.geos[0] if ctx.geos else "US", None, kw))
        for url, geo, cat, kw in jobs:
            try:
                res.articles += await self._fetch(ctx, url, geo, cat, kw)
                ok += 1
            except Exception as e:
                errors.append(str(e))
        if ok == 0 and errors:
            raise RuntimeError("; ".join(errors[:3]))
        return res

    async def search(self, ctx: CollectContext, keyword: str, geo: Optional[str] = None) -> CollectionResult:
        g = geo or (ctx.geos[0] if ctx.geos else "US")
        return CollectionResult(articles=await self._fetch(ctx, feed_url("search", g, query=keyword, when="7d"), g, None, keyword))
