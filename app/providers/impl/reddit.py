from __future__ import annotations

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.registry import register
from app.providers.impl._util import parse_atom, utcnow_hour


@register
class RedditProvider(Provider):
    name = "reddit"
    display_name = "Reddit (RSS, link only)"
    capabilities = Capabilities(trending=True, social=True)
    default_interval_minutes = 120
    terms_note = ("Reddit RSS feeds only: title, link and subreddit. Post content is never stored or shown (Reddit terms). "
                  "RSS carries no score, so the signal is the position in the day's top list (rank, lower is better).")
    SUBS = ("popular", "technology", "programming", "worldnews", "science", "business")

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        now = utcnow_hour()
        signals, errors = [], []
        for sub in self.SUBS:
            path = "r/popular/" if sub == "popular" else f"r/{sub}/top"
            params = None if sub == "popular" else {"t": "day"}
            try:
                xml = await ctx.http.get_text(f"https://www.reddit.com/{path}.rss", params=params)
            except Exception as e:  # Reddit rate-limits datacenter IPs; keep what we got
                errors.append(f"{sub}: {e}")
                continue
            for rank, e in enumerate(parse_atom(xml)[:25], start=1):
                if not e["title"]:
                    continue
                signals.append(Signal(provider=self.name, keyword=e["title"], metric_name="rank",
                                      metric_type=MetricType.MEASURED, value=float(rank), captured_at=now, geo=None,
                                      source_url=e["link"], extra={"subreddit": sub, "lower_is_better": True}))
        if not signals and errors:
            raise RuntimeError("reddit RSS unavailable: " + "; ".join(errors[:2]))
        return CollectionResult(signals=signals)
