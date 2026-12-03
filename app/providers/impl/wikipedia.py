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
        cats = await self._categories(ctx, [a.get("article", "") for a in articles[:70]])
        for a in articles:
            title = a.get("article", "")
            if title.startswith(SKIP_PREFIXES):
                continue
            signals.append(Signal(
                provider=self.name, keyword=title.replace("_", " "), metric_name="pageviews",
                metric_type=MetricType.MEASURED, value=float(a["views"]), captured_at=day, geo=None,
                category=cats.get(title),
                source_url=f"https://en.wikipedia.org/wiki/{quote(title)}",
                extra={"rank": a.get("rank"), "project": "en.wikipedia", "granularity": "daily"},
            ))
            if len(signals) >= 50:
                break
        return CollectionResult(signals=signals)

    async def _categories(self, ctx: CollectContext, titles: list) -> dict:
        """Category from each article's own Wikipedia short description ("English actor", "Indian politician"),
        matched with the shared whole-word rules. Best effort: any failure just leaves topics uncategorised."""
        from app.services.categorize import infer_category
        out: dict = {}
        titles = [t for t in titles if t and not t.startswith(SKIP_PREFIXES)]
        for i in range(0, len(titles), 50):
            batch = titles[i:i + 50]
            try:
                data = await ctx.http.get_json("https://en.wikipedia.org/w/api.php", params={
                    "action": "query", "format": "json", "prop": "description", "redirects": 1, "titles": "|".join(batch)})
            except Exception:
                continue
            q = data.get("query", {})
            norm = {n["from"]: n["to"] for n in q.get("normalized", [])}
            redir = {r["from"]: r["to"] for r in q.get("redirects", [])}
            desc = {p.get("title"): p.get("description") for p in q.get("pages", {}).values()}
            for t in batch:
                name = t.replace("_", " ")
                name = redir.get(norm.get(name, name), norm.get(name, name))
                d = desc.get(name)
                cat = infer_category(d) if d else None
                if cat:
                    out[t] = cat
        return out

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
