from __future__ import annotations

from datetime import datetime

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.registry import register
from app.providers.impl._util import from_epoch


@register
class MastodonProvider(Provider):
    name = "mastodon"
    display_name = "Mastodon"
    capabilities = Capabilities(trending=True, social=True)
    default_interval_minutes = 120
    terms_note = "mastodon.social public trends API (no auth). Instance-wide trending hashtags, uses per day."
    INSTANCE = "https://mastodon.social"

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        tags = await ctx.http.get_json(f"{self.INSTANCE}/api/v1/trends/tags", params={"limit": 20})
        signals = []
        for t in tags:
            for h in (t.get("history") or [])[:7]:
                day = from_epoch(int(h["day"]))
                signals.append(Signal(
                    provider=self.name, keyword="#" + t["name"], metric_name="uses", metric_type=MetricType.MEASURED,
                    value=float(h["uses"]), captured_at=day, geo=None, source_url=t.get("url"),
                    extra={"accounts": int(h.get("accounts", 0)), "instance": "mastodon.social"}))
        return CollectionResult(signals=signals)
