"""GDELT provider (lane B): global news volume timeline per tracked keyword plus recent article links.
GDELT DOC 2.0 is free; it asks for at most one request per 5 seconds."""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Optional

from app.providers.http import HttpError
from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import Article, CollectionResult, MetricType, Signal
from app.providers.registry import register

URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GAP_SECONDS = 5.2


def _dt(s: str) -> Optional[datetime]:
    for f in ("%Y%m%dT%H%M%SZ", "%Y%m%d%H%M%S"):
        try:
            return datetime.strptime(s, f)
        except (ValueError, TypeError):
            pass
    return None


@register
class GdeltProvider(Provider):
    name = "gdelt"
    display_name = "GDELT news volume"
    capabilities = Capabilities(news=True, interest_history=True)
    default_interval_minutes = 720  # GDELT 429s datacenter IPs under any real cadence; 12h plus scheduler backoff
    terms_note = ("GDELT DOC 2.0 (free, attribution to GDELT). Volume is the percent of all monitored news matching the query "
                  "(measured). GDELT aggressively rate limits datacenter IPs (429), so this provider runs on a long interval "
                  "with backoff and keeps earlier data when throttled; no proxy or paid route is used.")
    max_keywords_per_run = 5
    sleep = staticmethod(asyncio.sleep)

    async def _lookup(self, ctx: CollectContext, keyword: str, timespan: str = "7d") -> CollectionResult:
        res = CollectionResult()
        vol = await ctx.http.get_json(URL, params={"query": keyword, "mode": "timelinevol", "format": "json", "timespan": timespan})
        for series in (vol or {}).get("timeline", []):
            for pt in series.get("data", []):
                when = _dt(pt.get("date"))
                if when is not None and pt.get("value") is not None:
                    res.signals.append(Signal(provider=self.name, keyword=keyword, metric_name="news_volume_pct",
                                              metric_type=MetricType.MEASURED, value=float(pt["value"]), captured_at=when,
                                              source_url="https://www.gdeltproject.org/"))
        await self.sleep(GAP_SECONDS)
        art = await ctx.http.get_json(URL, params={"query": keyword, "mode": "artlist", "format": "json",
                                                   "maxrecords": 30, "sort": "datedesc", "timespan": timespan})
        for a in (art or {}).get("articles", []):
            if a.get("url") and a.get("title"):
                res.articles.append(Article(provider=self.name, url=a["url"], title=a["title"], source=a.get("domain"),
                                            published_at=_dt(a.get("seendate")), keyword=keyword,
                                            language=(a.get("language") or "")[:10] or None,
                                            extra={"sourcecountry": a.get("sourcecountry")}))
        return res

    async def search(self, ctx: CollectContext, keyword: str, geo: Optional[str] = None) -> CollectionResult:
        return await self._lookup(ctx, keyword)

    async def lookup_articles(self, ctx: CollectContext, keyword: str, timespan: str = "7d") -> CollectionResult:
        """Article links only (one request, no volume timeline). Used by the live keyword news search, which must
        answer in seconds; `search` stays the slow two-request form."""
        res = CollectionResult()
        art = await ctx.http.get_json(URL, params={"query": keyword, "mode": "artlist", "format": "json",
                                                   "maxrecords": 50, "sort": "datedesc", "timespan": timespan})
        for a in (art or {}).get("articles", []):
            if a.get("url") and a.get("title"):
                res.articles.append(Article(provider=self.name, url=a["url"], title=a["title"], source=a.get("domain"),
                                            published_at=_dt(a.get("seendate")), keyword=keyword,
                                            language=(a.get("language") or "")[:10] or None,
                                            extra={"sourcecountry": a.get("sourcecountry"), "via": "live_search"}))
        return res

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        out, errors = CollectionResult(), []
        for i, kw in enumerate(ctx.keywords[: self.max_keywords_per_run]):
            if i:
                await self.sleep(GAP_SECONDS)
            try:
                part = await self._lookup(ctx, kw)
            except HttpError as e:
                errors.append(f"{kw}: {e}")
                if e.status_code == 429:  # throttled: stop hammering, keep what earlier keywords returned
                    break
                continue
            except Exception as e:
                errors.append(f"{kw}: {e}")
                continue
            out.signals += part.signals
            out.articles += part.articles
        if errors and out.item_count == 0:
            raise RuntimeError("; ".join(errors[:3]))
        return out
