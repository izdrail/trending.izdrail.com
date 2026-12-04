"""ignix.social Instagram hashtag totals (U3b). Weekly, aggregates only.

TERMS OVERRIDE: https://ignix.social/legal/terms and /legal/acceptable-use forbid scraping, crawling and bots "except
through features we provide". robots.txt allows /trends (checked 4 Dec 2026). Stefan Bogdanescu was told this and chose
to scrape anyway (WhatsApp, 4 Dec 2026 06:09 GMT: "Override and scrape it anyway (your risk call)"). This is his explicit
decision, documented here and in docs/instagram.md. Keep the footprint small: about 14 requests a week, 2s apart, a URL-only
User-Agent, robots.txt read first and honoured, stop on any 403/429.

What is stored: hashtag name, the rounded public post total, the position in the category list and the size bucket,
per week. What is NEVER stored: the "viral reels" section of these pages (creator usernames, follower counts, captions,
thumbnails, video links) is not parsed at all.

Growth is not published by the site. It is derived by us from successive weekly totals (derived, not measured)."""
from __future__ import annotations

import html
import re
from datetime import datetime
from typing import Dict, List, Optional

from app.core.instagram import HASHTAG_RANK_PREFIX, PROVIDER_HASHTAG_IGNIX
from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.http import HttpError
from app.providers.impl.instagram_audio_kabo import parse_count
from app.providers.registry import register

BASE = "https://ignix.social"
INDEX = f"{BASE}/trends/hashtags/instagram"
ROBOTS = f"{BASE}/robots.txt"
SPACING_S = 2.0
#: Ignix topic slug -> our category slug (None: no matching category)
CATEGORY_MAP: Dict[str, Optional[str]] = {
    "ai": "ai", "art": "entertainment", "beauty": None, "business": "business", "creators": "marketing",
    "dance": "entertainment", "fashion": None, "fitness": "health", "food": None, "home": None, "pets": None,
    "products": "marketing", "travel": "travel",
}
_DATE_SLUG = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ROW = re.compile(
    r'<tr><td[^>]*>(\d+)</td><td[^>]*><a href="https://www\.instagram\.com/explore/tags/([^/"]+)/"[^>]*>.*?</a></td>'
    r'<td[^>]*>([^<]+)</td><td[^>]*><span[^>]*>([^<]+)</span></td></tr>', re.S)
_UPDATED = re.compile(r"Updated ([A-Z][a-z]+ \d{1,2}, \d{4})")
_TABLE = re.compile(r"<table.*?</table>", re.S)


def parse_category_slugs(index_html: str) -> List[str]:
    seen, out = set(), []
    for slug in re.findall(r'href="/trends/hashtags/instagram/([a-z0-9-]+)"', index_html):
        if slug not in seen and not _DATE_SLUG.match(slug):
            seen.add(slug)
            out.append(slug)
    return out


def parse_week(page: str) -> Optional[datetime]:
    m = _UPDATED.search(page)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%B %d, %Y")
    except ValueError:
        return None


def parse_hashtag_table(page: str) -> List[dict]:
    """Only the 'Most used hashtags' table. Nothing outside it (notably the viral-reels section) is read."""
    m = _TABLE.search(page)
    if not m:
        return []
    out = []
    for rank, name, posts, size in _ROW.findall(m.group(0)):
        total = parse_count(html.unescape(posts))
        name = html.unescape(name).strip().lower()
        if total is not None and name:
            out.append({"rank": int(rank), "name": name, "posts": total, "size": html.unescape(size).strip()})
    return out


def build_signals(category: str, page: str) -> List[Signal]:
    week = parse_week(page)
    if week is None:
        raise RuntimeError(f"ignix {category}: no 'Updated' week date; layout changed, refusing to guess")
    rows = parse_hashtag_table(page)
    if not rows:
        raise RuntimeError(f"ignix {category}: no hashtag rows; layout changed")
    cat = CATEGORY_MAP.get(category)
    sigs: List[Signal] = []
    for r in rows:
        key = f"#{r['name']}"
        extra = {"source": "ignix", "third_party": True, "ignix_category": category, "size": r["size"]}
        url = f"https://www.instagram.com/explore/tags/{r['name']}/"
        sigs.append(Signal(provider=PROVIDER_HASHTAG_IGNIX, keyword=key, metric_name="hashtag_posts_total",
                           metric_type=MetricType.ESTIMATE, value=r["posts"], captured_at=week, geo=None, category=cat,
                           source_url=url, extra=extra))
        sigs.append(Signal(provider=PROVIDER_HASHTAG_IGNIX, keyword=key, metric_name=f"{HASHTAG_RANK_PREFIX}{category}",
                           metric_type=MetricType.MEASURED, value=float(r["rank"]), captured_at=week, geo=None, category=cat,
                           source_url=url, extra={**extra, "lower_is_better": True}))
    return sigs


async def robots_allows(http, url: str = INDEX) -> bool:
    from urllib.robotparser import RobotFileParser
    try:
        text = await http.get_text(ROBOTS)
    except HttpError as e:
        if e.status_code == 404:
            return True
        raise RuntimeError(f"could not read ignix robots.txt ({e}); not fetching") from e
    rp = RobotFileParser()
    rp.parse(text.splitlines())
    return rp.can_fetch("*", url)


@register
class InstagramHashtagIgnixProvider(Provider):
    name = PROVIDER_HASHTAG_IGNIX
    display_name = "Instagram hashtags (ignix.social totals)"
    capabilities = Capabilities(social=True)
    default_interval_minutes = 10080   # the source updates every Monday
    required_env = ("INSTAGRAM_HASHTAG_IGNIX_ENABLED",)
    terms_note = ("Third-party weekly sample from ignix.social. Its terms forbid automated access; scraping it is Stefan's "
                  "explicit override (4 Dec 2026). Stores hashtag totals (rounded, estimate), category rank and size bucket only; "
                  "no creators, captions or reels. Weekly growth is derived by us from successive totals.")

    def status(self, env, enabled: bool = True):
        from app.core.instagram import flag_on
        from app.providers.base import ProviderStatus
        if not flag_on(env.get("INSTAGRAM_HASHTAG_IGNIX_ENABLED")):
            return ProviderStatus.UNAVAILABLE if enabled else ProviderStatus.DISABLED
        return super().status({**env, "INSTAGRAM_HASHTAG_IGNIX_ENABLED": "1"}, enabled)

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        # No automatic retries: a 403/429 must cost exactly one request (Retry-After is honoured by stopping until next week's run).
        saved, ctx.http.retries = ctx.http.retries, 0
        try:
            return await self._collect(ctx)
        finally:
            ctx.http.retries = saved

    async def _collect(self, ctx: CollectContext) -> CollectionResult:
        if not await robots_allows(ctx.http):
            raise RuntimeError("ignix robots.txt disallows /trends; not fetching")
        slugs = parse_category_slugs(await ctx.http.get_text(INDEX))
        slugs = [s for s in slugs if s in CATEGORY_MAP] or []
        if not slugs:
            raise RuntimeError("ignix index lists no known categories; layout changed")
        signals, errors = [], []
        for n, slug in enumerate(slugs):
            if n:
                await ctx.http._sleep(SPACING_S)
            try:
                signals += build_signals(slug, await ctx.http.get_text(f"{INDEX}/{slug}"))
            except Exception as e:
                errors.append(f"{slug}: {e}")
                if isinstance(e, HttpError) and e.status_code in (403, 429):
                    break  # blocked or rate limited: stop, do not hammer the other pages
        if not signals:
            raise RuntimeError("ignix returned nothing usable: " + "; ".join(errors[:3]))
        return CollectionResult(signals=signals)
