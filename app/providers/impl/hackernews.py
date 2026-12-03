from __future__ import annotations

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.registry import register
from app.providers.impl._util import from_epoch, utcnow_hour


@register
class HackerNewsProvider(Provider):
    name = "hackernews"
    display_name = "Hacker News"
    capabilities = Capabilities(trending=True, social=True)
    default_interval_minutes = 30
    terms_note = "HN front page via the public Algolia HN Search API. Link, title and points only."

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        data = await ctx.http.get_json("https://hn.algolia.com/api/v1/search",
                                       params={"tags": "front_page", "hitsPerPage": 40})
        now = utcnow_hour()
        signals = []
        for h in data.get("hits", []):
            title = h.get("title")
            if not title:
                continue
            hn_url = f"https://news.ycombinator.com/item?id={h['objectID']}"
            signals.append(Signal(
                provider=self.name, keyword=title, metric_name="points", metric_type=MetricType.MEASURED,
                value=float(h.get("points") or 0), captured_at=now, geo=None, category="technology",
                source_url=h.get("url") or hn_url,
                extra={"comments": h.get("num_comments"), "discussion_url": hn_url, "author": h.get("author"),
                       "posted_at": h.get("created_at")},
            ))
        return CollectionResult(signals=signals)
