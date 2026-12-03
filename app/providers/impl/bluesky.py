from __future__ import annotations

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.registry import register
from app.providers.impl._util import utcnow_hour


@register
class BlueskyProvider(Provider):
    name = "bluesky"
    display_name = "Bluesky"
    capabilities = Capabilities(trending=True, social=True)
    default_interval_minutes = 120
    terms_note = "Bluesky public AppView app.bsky.unspecced.getTrendingTopics (no auth). Rank is the source's own ordering; no volume is published."

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        data = await ctx.http.get_json("https://public.api.bsky.app/xrpc/app.bsky.unspecced.getTrendingTopics",
                                       params={"limit": 25})
        now = utcnow_hour()
        signals = []
        for i, t in enumerate(data.get("topics", []), start=1):
            topic = (t.get("topic") or "").strip()
            if not topic:
                continue
            link = t.get("link") or ""
            url = link if link.startswith("http") else f"https://bsky.app{link}" if link else None
            signals.append(Signal(provider=self.name, keyword=topic, metric_name="rank", metric_type=MetricType.MEASURED,
                                  value=float(i), captured_at=now, geo=None, source_url=url,
                                  extra={"lower_is_better": True}))
        return CollectionResult(signals=signals)
