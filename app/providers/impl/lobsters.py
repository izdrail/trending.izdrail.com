from __future__ import annotations

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.registry import register
from app.providers.impl._util import utcnow_hour


@register
class LobstersProvider(Provider):
    name = "lobsters"
    display_name = "Lobsters"
    capabilities = Capabilities(trending=True, social=True)
    default_interval_minutes = 60
    terms_note = "Lobsters public hottest.json. Title, score and link only."

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        items = await ctx.http.get_json("https://lobste.rs/hottest.json")
        now = utcnow_hour()
        signals = [
            Signal(provider=self.name, keyword=i["title"], metric_name="score", metric_type=MetricType.MEASURED,
                   value=float(i.get("score", 0)), captured_at=now, geo=None, category="technology",
                   source_url=i.get("url") or i.get("comments_url"),
                   extra={"comments": i.get("comment_count"), "tags": i.get("tags", []),
                          "discussion_url": i.get("comments_url")})
            for i in items if i.get("title")
        ]
        return CollectionResult(signals=signals)
