from __future__ import annotations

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


@register
class YouTubeProvider(Provider):
    name = "youtube"
    display_name = "YouTube (Data API)"
    capabilities = Capabilities(videos=True, trending=True, geo=True)
    default_interval_minutes = 360
    required_env = ("YOUTUBE_API_KEY",)
    terms_note = "YouTube Data API v3, free quota (10,000 units/day; videos.list costs 1 unit). Needs YOUTUBE_API_KEY in the environment; unavailable until set."

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        key = ctx.env.get("YOUTUBE_API_KEY")
        now = utcnow_hour()
        videos = []
        for geo in ctx.geos:
            data = await ctx.http.get_json("https://www.googleapis.com/youtube/v3/videos", params={
                "part": "snippet,statistics", "chart": "mostPopular", "regionCode": geo, "maxResults": 25, "key": key})
            for v in data.get("items", []):
                sn, st = v.get("snippet", {}), v.get("statistics", {})
                videos.append(Video(
                    provider=self.name, video_id=v["id"], title=sn.get("title", ""),
                    url=f"https://www.youtube.com/watch?v={v['id']}", channel=sn.get("channelTitle"),
                    published_at=parse_iso(sn.get("publishedAt")), views=_int(st.get("viewCount")),
                    likes=_int(st.get("likeCount")), geo=geo, category=CATEGORY_MAP.get(sn.get("categoryId")),
                    captured_at=now))
        return CollectionResult(videos=videos)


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
