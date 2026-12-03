from __future__ import annotations

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.impl._util import utcnow_hour
from app.providers.registry import register

BASE = "https://dev.to/api/articles"


def _tags(a: dict) -> list:
    t = a.get("tag_list")
    if isinstance(t, str):
        t = [x.strip() for x in t.split(",")]
    return [x for x in (t or []) if x]


@register
class DevToProvider(Provider):
    name = "devto"
    display_name = "DEV Community"
    capabilities = Capabilities(trending=True, social=True)
    default_interval_minutes = 60
    terms_note = "Forem public API (dev.to/api/articles), no key. Title, reactions, comments, tags and link only; no article bodies."

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        now = utcnow_hour()
        seen: dict = {}
        # top of the last day (measured reactions) and the rising feed
        for label, params in (("top", {"top": 1, "per_page": 30}), ("rising", {"state": "rising", "per_page": 30})):
            items = await ctx.http.get_json(BASE, params=params)
            for a in items or []:
                if not a.get("title") or not a.get("url"):
                    continue
                cur = seen.get(a["id"])
                if cur:
                    cur["feeds"].append(label)
                    continue
                seen[a["id"]] = {"a": a, "feeds": [label]}
        signals = [
            Signal(provider=self.name, keyword=v["a"]["title"].strip(), metric_name="reactions",
                   metric_type=MetricType.MEASURED, value=float(v["a"].get("public_reactions_count") or 0),
                   captured_at=now, geo=None, category="technology", source_url=v["a"]["url"],
                   extra={"comments": v["a"].get("comments_count"), "tags": _tags(v["a"]),
                          "discussion_url": v["a"]["url"], "feeds": v["feeds"],
                          "published_at": v["a"].get("published_timestamp")})
            for v in seen.values()
        ]
        return CollectionResult(signals=signals)
