"""Google Trends providers (lane B).

google_trends      : daily trending searches from the public RSS feed (works without the throttled internal API).
google_trends_interest : interest over time (0-100 index) and related/rising queries for tracked keywords via trendspy,
                     with backoff. trendspy is synchronous and keeps its own session, so it runs in a worker thread.
                     This is the one provider that does not go through ctx.http (documented exception)."""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, Callable, List, Optional

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import Article, CollectionResult, MetricType, Signal
from app.providers.proxy import proxy_for
from app.providers.registry import register
from app.services.news_utils import parse_trends_rss

RSS_URL = "https://trends.google.com/trending/rss"


def _hour() -> datetime:
    return datetime.utcnow().replace(minute=0, second=0, microsecond=0)


@register
class GoogleTrendsProvider(Provider):
    name = "google_trends"
    display_name = "Google Trends (trending now)"
    capabilities = Capabilities(trending=True, news=True, geo=True)
    default_interval_minutes = 60
    terms_note = "Google Trends public RSS feed. Traffic is a lower-bound bucket (e.g. 200+), so it is labelled estimate."

    async def _one(self, ctx: CollectContext, geo: str, now: datetime) -> CollectionResult:
        text = await ctx.http.get_text(RSS_URL, params={"geo": geo})
        res = CollectionResult()
        for it in parse_trends_rss(text):
            kw = it["keyword"]
            if it["traffic"] is not None:
                res.signals.append(Signal(provider=self.name, keyword=kw, metric_name="search_volume_bucket",
                                          metric_type=MetricType.ESTIMATE, value=it["traffic"], captured_at=now, geo=geo,
                                          source_url=it["link"], extra={"raw": it["traffic_raw"]}))
            res.signals.append(Signal(provider=self.name, keyword=kw, metric_name="trending_rank",
                                      metric_type=MetricType.MEASURED, value=float(it["rank"]), captured_at=now, geo=geo,
                                      source_url=it["link"]))
            for n in it["news"]:
                res.articles.append(Article(provider=self.name, url=n["url"], title=n["title"], source=n["source"],
                                            published_at=it["published_at"], keyword=kw, country=geo,
                                            summary=(n["snippet"] or None) and n["snippet"][:280]))
        return res

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        now = _hour()
        out, errors = CollectionResult(), []
        for geo in ctx.geos:
            try:
                part = await self._one(ctx, geo, now)
            except Exception as e:  # one geo failing must not hide the others
                errors.append(f"{geo}: {e}")
                continue
            out.signals += part.signals
            out.articles += part.articles
        if errors and out.item_count == 0:
            raise RuntimeError("; ".join(errors))
        return out


def _default_client(proxy=None):
    from trendspy import Trends
    t = Trends(request_delay=4.0, proxy=proxy)
    try:  # look like a normal visit to the Trends site
        t.session.headers.update({"Referer": "https://trends.google.com/trends/explore", "Accept-Language": "en-US,en;q=0.9"})
    except Exception:
        pass
    return t


def _col(df: Any, kw: str):
    return df[kw] if kw in getattr(df, "columns", []) else None


@register
class GoogleTrendsInterestProvider(Provider):
    name = "google_trends_interest"
    display_name = "Google Trends (interest and related)"
    capabilities = Capabilities(interest_history=True, geo=True)
    default_interval_minutes = 720  # throttled from datacenter IPs; the scheduler multiplies this by 2^failures (max 8x) after a 429
    terms_note = "Google Trends interest is a relative 0-100 index per query, not a search count. Related queries with 'Breakout' are stored as growth 5000."
    max_keywords_per_run = 3
    client_factory: Callable[[], Any] = staticmethod(_default_client)

    def _fetch(self, keyword: str, geo: str, timeframe: str, proxy: Optional[str] = None) -> CollectionResult:
        tr = self.client_factory(proxy=proxy) if proxy else self.client_factory()
        res = CollectionResult()
        df = tr.interest_over_time([keyword], geo=geo or "", timeframe=timeframe)
        series = _col(df, keyword)
        if series is not None:
            for ts, v in series.items():
                res.signals.append(Signal(provider=self.name, keyword=keyword, metric_name="interest",
                                          metric_type=MetricType.INDEX, value=float(v),
                                          captured_at=ts.to_pydatetime().replace(tzinfo=None), geo=geo or None))
        rq = tr.related_queries(keyword, geo=geo or "", timeframe=timeframe) or {}
        now = _hour()
        for kind, metric in (("rising", "related_rising_growth_pct"), ("top", "related_top_index")):
            tbl = rq.get(kind)
            if tbl is None or getattr(tbl, "empty", True):
                continue
            for _, row in tbl.iterrows():
                q = str(row.get("query", "")).strip()
                if not q:
                    continue
                val = row.get("value")
                val = 5000.0 if str(val).lower() == "breakout" else float(val)
                res.signals.append(Signal(provider=self.name, keyword=q, metric_name=metric, metric_type=MetricType.INDEX,
                                          value=val, captured_at=now, geo=geo or None, extra={"parent": keyword}))
        return res

    async def _lookup(self, keyword: str, geo: Optional[str], timeframe: str, proxy: Optional[str] = None) -> CollectionResult:
        return await asyncio.to_thread(self._fetch, keyword, geo or "", timeframe, proxy)

    async def search(self, ctx: CollectContext, keyword: str, geo: Optional[str] = None) -> CollectionResult:
        return await self._lookup(keyword, geo, "today 1-m", proxy_for(self.name, ctx.env))

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        if not ctx.keywords:
            return CollectionResult()
        out, errors, n = CollectionResult(), [], 0
        for kw in ctx.keywords[: self.max_keywords_per_run]:
            for geo in (ctx.geos[:1] or [None]):
                n += 1
                try:
                    part = await self._lookup(kw, geo, "today 1-m", proxy_for(self.name, ctx.env))
                except Exception as e:
                    errors.append(f"{kw}: {e}")
                    if "quota" in str(e).lower() or "429" in str(e):
                        if out.signals:  # keep what we have and stop; never keep hitting a throttled endpoint
                            return out
                        raise RuntimeError(f"Google Trends throttled: {e}")
                    continue
                out.signals += part.signals
        if errors and out.item_count == 0:
            raise RuntimeError("; ".join(errors))
        return out
