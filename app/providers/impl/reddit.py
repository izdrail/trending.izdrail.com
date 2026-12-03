from __future__ import annotations

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.http import HttpClient, HttpError
from app.providers.proxy import proxy_for
from app.providers.impl._util import parse_atom, utcnow_hour
from app.providers.registry import register

JSON_HOST = "https://old.reddit.com"
RSS_HOST = "https://www.reddit.com"


@register
class RedditProvider(Provider):
    name = "reddit"
    display_name = "Reddit (title, link, score)"
    capabilities = Capabilities(trending=True, social=True)
    default_interval_minutes = 180
    terms_note = ("Reddit listing JSON (old.reddit.com, unauthenticated) with RSS as fallback. Only title, link, subreddit "
                  "and score are stored; post bodies are never stored or shown (Reddit terms). The RSS fallback has no score, so it "
                  "records the position in the day's top list (rank, lower is better). Reddit often blocks datacenter IPs; "
                  "when blocked the run fails and the scheduler backs off.")
    SUBS = ("popular", "technology", "programming", "worldnews", "science", "business")
    SPACING_S = 2.0

    async def _json(self, ctx, sub, now):
        path = "r/popular/hot" if sub == "popular" else f"r/{sub}/top"
        params = {"limit": 25, "raw_json": 1}
        if sub != "popular":
            params["t"] = "day"
        data = await ctx.http.get_json(f"{JSON_HOST}/{path}.json", params=params)
        out = []
        for c in (data.get("data", {}).get("children") or []):
            d = c.get("data", {})
            if not d.get("title") or not d.get("permalink") or d.get("over_18"):
                continue
            out.append(Signal(provider=self.name, keyword=d["title"], metric_name="score", metric_type=MetricType.MEASURED,
                              value=float(d.get("score") or 0), captured_at=now, geo=None,
                              source_url="https://www.reddit.com" + d["permalink"],
                              extra={"subreddit": sub, "comments": d.get("num_comments")}))
        return out

    async def _rss(self, ctx, sub, now):
        path = "r/popular/hot" if sub == "popular" else f"r/{sub}/top"
        xml = await ctx.http.get_text(f"{RSS_HOST}/{path}.rss", params=None if sub == "popular" else {"t": "day"})
        return [Signal(provider=self.name, keyword=e["title"], metric_name="rank", metric_type=MetricType.MEASURED,
                       value=float(rank), captured_at=now, geo=None, source_url=e["link"],
                       extra={"subreddit": sub, "lower_is_better": True})
                for rank, e in enumerate(parse_atom(xml)[:25], start=1) if e["title"]]

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        proxy = proxy_for(self.name, ctx.env)
        if not proxy:
            return await self._collect(ctx)
        own = HttpClient(proxy=proxy)  # only this provider's traffic goes through the proxy
        try:
            return await self._collect(CollectContext(http=own, geos=ctx.geos, keywords=ctx.keywords, env=ctx.env))
        finally:
            await own.aclose()

    async def _collect(self, ctx: CollectContext) -> CollectionResult:
        now = utcnow_hour()
        signals, errors = [], []
        blocked = False
        for n, sub in enumerate(self.SUBS):
            if blocked:
                break
            if n:
                await ctx.http._sleep(self.SPACING_S)
            for fn in (self._json, self._rss):
                try:
                    signals += await fn(ctx, sub, now)
                    break
                except Exception as e:
                    errors.append(f"{sub} {fn.__name__[1:]}: {e}")
                    # blocked / rate limited: stop everything, do not hammer sibling endpoints or other subreddits
                    if isinstance(e, HttpError) and e.status_code in (403, 429):
                        blocked = True
                        break
        if not signals and errors:
            raise RuntimeError("reddit blocked or unavailable: " + "; ".join(errors[:2]))
        return CollectionResult(signals=signals)
