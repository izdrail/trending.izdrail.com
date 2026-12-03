from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional
from urllib.parse import quote

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.registry import register

BASE = "https://wikimedia.org/api/rest_v1/metrics/pageviews"
SKIP_PREFIXES = ("Special:", "Main_Page", "Wikipedia:", "Portal:", "Help:", "File:", "Category:", "Talk:", "-")


@register
class WikipediaProvider(Provider):
    name = "wikipedia"
    display_name = "Wikipedia"
    capabilities = Capabilities(trending=True, interest_history=True)
    default_interval_minutes = 360
    terms_note = "Wikimedia REST pageviews API (CC0 data). Requests carry an identified User-Agent as Wikimedia policy requires."

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        day = (datetime.utcnow() - timedelta(days=2)).replace(hour=0, minute=0, second=0, microsecond=0)
        url = f"{BASE}/top/en.wikipedia/all-access/{day:%Y/%m/%d}"
        data = await ctx.http.get_json(url)
        articles = data["items"][0]["articles"]
        signals = []
        for a in articles:
            title = a.get("article", "")
            if title.startswith(SKIP_PREFIXES):
                continue
            signals.append(Signal(
                provider=self.name, keyword=title.replace("_", " "), metric_name="pageviews",
                metric_type=MetricType.MEASURED, value=float(a["views"]), captured_at=day, geo=None,
                source_url=f"https://en.wikipedia.org/wiki/{quote(title)}",
                extra={"rank": a.get("rank"), "project": "en.wikipedia", "granularity": "daily"},
            ))
            if len(signals) >= 50:
                break
        return CollectionResult(signals=signals)

    async def search(self, ctx: CollectContext, keyword: str, geo: Optional[str] = None) -> CollectionResult:
        """Daily pageviews for the article titled like the keyword (last 30 days)."""
        title = quote(keyword.strip().replace(" ", "_"), safe="")
        end = datetime.utcnow() - timedelta(days=1)
        start = end - timedelta(days=30)
        url = f"{BASE}/per-article/en.wikipedia/all-access/user/{title}/daily/{start:%Y%m%d}/{end:%Y%m%d}"
        data = await ctx.http.get_json(url)
        signals = [
            Signal(provider=self.name, keyword=keyword.strip(), metric_name="pageviews",
                   metric_type=MetricType.MEASURED, value=float(i["views"]),
                   captured_at=datetime.strptime(i["timestamp"][:8], "%Y%m%d"), geo=None,
                   source_url=f"https://en.wikipedia.org/wiki/{title}", extra={"granularity": "daily"})
            for i in data.get("items", [])
        ]
        return CollectionResult(signals=signals)
