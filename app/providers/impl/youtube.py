from __future__ import annotations

import time
from datetime import timedelta
from typing import Dict, List

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult, Video
from app.providers.registry import register
from app.providers.impl._util import parse_atom, parse_iso, utcnow_hour

CATEGORY_MAP = {"10": None, "20": "gaming", "17": "sports", "25": "politics", "28": "technology", "27": "education",
                "24": "entertainment", "23": "entertainment", "22": None, "26": None, "1": None, "2": "automotive"}


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


_last_search: Dict[str, float] = {}  # process-local; a restart simply allows one early search run


def _video(v: dict, geo, now, keyword=None) -> Video:
    sn, st = v.get("snippet", {}), v.get("statistics", {})
    return Video(provider="youtube", video_id=v["id"], title=sn.get("title", ""),
                 url=f"https://www.youtube.com/watch?v={v['id']}", channel=sn.get("channelTitle"),
                 published_at=parse_iso(sn.get("publishedAt")), views=_int(st.get("viewCount")),
                 likes=_int(st.get("likeCount")), geo=geo, category=CATEGORY_MAP.get(sn.get("categoryId")),
                 keyword=keyword, captured_at=now)


@register
class YouTubeProvider(Provider):
    name = "youtube"
    display_name = "YouTube (Data API)"
    capabilities = Capabilities(videos=True, trending=True, geo=True)
    default_interval_minutes = 120
    required_env = ("YOUTUBE_API_KEY",)
    terms_note = "YouTube Data API v3, free quota (10,000 units/day; videos.list costs 1 unit; tracked-keyword search.list costs ~100 units per keyword, so it runs at most every YOUTUBE_SEARCH_INTERVAL_HOURS=6 for YOUTUBE_SEARCH_MAX_KEYWORDS=3). Needs YOUTUBE_API_KEY in the environment; unavailable until set."

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        key = ctx.env.get("YOUTUBE_API_KEY")
        now = utcnow_hour()
        videos: List[Video] = []
        for geo in ctx.geos:
            data = await ctx.http.get_json("https://www.googleapis.com/youtube/v3/videos", params={
                "part": "snippet,statistics", "chart": "mostPopular", "regionCode": geo, "maxResults": 25, "key": key})
            videos += [_video(v, geo, now) for v in data.get("items", [])]
        videos += await self._search_tracked(ctx, key, now)
        return CollectionResult(videos=videos)

    async def _search_tracked(self, ctx: CollectContext, key, now) -> List[Video]:
        """search.list over tracked keywords (100 quota units each), then videos.list for statistics (1 unit per call)."""
        if not ctx.keywords:
            return []
        hours = float(ctx.env.get("YOUTUBE_SEARCH_INTERVAL_HOURS", 6))
        if time.monotonic() - _last_search.get("t", -1e12) < hours * 3600:
            return []
        limit = int(ctx.env.get("YOUTUBE_SEARCH_MAX_KEYWORDS", 3))
        out: List[Video] = []
        for kw in ctx.keywords[:limit]:
            found = await ctx.http.get_json("https://www.googleapis.com/youtube/v3/search", params={
                "part": "id", "type": "video", "q": kw, "order": "viewCount", "maxResults": 10,
                "publishedAfter": (now - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ"), "key": key})
            ids = [i["id"]["videoId"] for i in found.get("items", []) if i.get("id", {}).get("videoId")]
            if not ids:
                continue
            data = await ctx.http.get_json("https://www.googleapis.com/youtube/v3/videos", params={
                "part": "snippet,statistics", "id": ",".join(ids), "key": key})
            out += [_video(v, None, now, keyword=kw) for v in data.get("items", [])]
        _last_search["t"] = time.monotonic()
        return out


@register
class YouTubeRssProvider(Provider):
    """Keyless fallback: latest uploads of channels listed in YOUTUBE_CHANNEL_IDS (comma separated)."""
    name = "youtube_rss"
    display_name = "YouTube channel feeds (RSS)"
    capabilities = Capabilities(videos=True)
    default_interval_minutes = 360
    terms_note = "Public channel Atom feeds. Titles and links only; no view counts. Set YOUTUBE_CHANNEL_IDS to enable results."

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        ids = [c.strip() for c in ctx.env.get("YOUTUBE_CHANNEL_IDS", "").split(",") if c.strip()]
        now = utcnow_hour()
        videos = []
        for cid in ids:
            xml = await ctx.http.get_text("https://www.youtube.com/feeds/videos.xml", params={"channel_id": cid})
            for e in parse_atom(xml)[:15]:
                vid = (e["id"] or "").split(":")[-1]
                if not vid or not e["title"]:
                    continue
                videos.append(Video(provider=self.name, video_id=vid, title=e["title"], url=e["link"] or f"https://www.youtube.com/watch?v={vid}",
                                    channel=e["author"], published_at=parse_iso(e["published"]), captured_at=now))
        return CollectionResult(videos=videos)
