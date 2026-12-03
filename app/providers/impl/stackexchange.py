from __future__ import annotations

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.registry import register
from app.providers.impl._util import utcnow_hour
import html


@register
class StackExchangeProvider(Provider):
    name = "stackexchange"
    display_name = "Stack Exchange"
    capabilities = Capabilities(trending=True, social=True)
    default_interval_minutes = 120
    terms_note = "Stack Exchange API v2.3 without a key (300 requests/day/IP). Titles, scores and links, with attribution."
    SITES = ("stackoverflow", "superuser", "serverfault")

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        now = utcnow_hour()
        signals = []
        for site in self.SITES:
            data = await ctx.http.get_json("https://api.stackexchange.com/2.3/questions", params={
                "order": "desc", "sort": "hot", "site": site, "pagesize": 25})
            for q in data.get("items", []):
                signals.append(Signal(
                    provider=self.name, keyword=html.unescape(q.get("title", "")), metric_name="score",
                    metric_type=MetricType.MEASURED, value=float(q.get("score", 0)), captured_at=now, geo=None,
                    category="software-development" if site == "stackoverflow" else "technology",
                    source_url=q.get("link"),
                    extra={"site": site, "tags": q.get("tags", []), "answers": q.get("answer_count"),
                           "views": q.get("view_count")},
                ))
        return CollectionResult(signals=signals)
