from __future__ import annotations

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.registry import register
from app.providers.impl._util import parse_atom, parse_iso, utcnow_hour


@register
class ProductHuntProvider(Provider):
    name = "producthunt"
    display_name = "Product Hunt"
    capabilities = Capabilities(trending=True, social=True)
    default_interval_minutes = 180
    terms_note = "Public Atom feed (https://www.producthunt.com/feed). No votes in the feed, so each launch is a count of 1, not a popularity score."

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        entries = parse_atom(await ctx.http.get_text("https://www.producthunt.com/feed"))
        now = utcnow_hour()
        signals = [
            Signal(provider=self.name, keyword=e["title"], metric_name="launches", metric_type=MetricType.MEASURED,
                   value=1.0, captured_at=now, geo=None, category="technology", source_url=e["link"],
                   extra={"published_at": e["published"], "maker": e["author"]})
            for e in entries if e["title"]
        ]
        return CollectionResult(signals=signals)
