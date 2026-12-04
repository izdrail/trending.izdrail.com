"""Instagram providers (U1 skeleton). Official Graph API only, no scraping, no paid third-party APIs.
Collectors land in U3 (hashtags) and U4 (audio). Until then, and until a Meta app with Instagram Public Content Access
is approved, these stay UNAVAILABLE (INSTAGRAM_ENABLED unset) and never run. See docs/instagram.md."""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from app.core.instagram import (MAX_PAGE_SIZE, MAX_UNIQUE_HASHTAGS_PER_7D, PROVIDER_AUDIO, PROVIDER_HASHTAG,
                                RECENT_MEDIA_WINDOW_HOURS, flag_on)
from app.providers.base import Capabilities, CollectContext, Provider, ProviderStatus
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.registry import register

_ENV = ("INSTAGRAM_ENABLED", "IG_ACCESS_TOKEN", "IG_USER_ID")


class _InstagramBase(Provider):
    required_env = _ENV
    capabilities = Capabilities(social=True, trending=True)

    def status(self, env, enabled: bool = True):
        # INSTAGRAM_ENABLED=false/0 must keep it off even when a token is set: only 1/true/yes/on count
        if not flag_on(env.get("INSTAGRAM_ENABLED")):
            return ProviderStatus.UNAVAILABLE if enabled else ProviderStatus.DISABLED
        return super().status({**env, "INSTAGRAM_ENABLED": "1"}, enabled)

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        raise RuntimeError(f"{self.name} collector is not implemented yet")


GRAPH = "https://graph.facebook.com"
GRAPH_VERSION_DEFAULT = "v25.0"   # the version Meta's hashtag-search reference uses; its expiry is July 2028 (v21.0 expires 21 Jan 2027). Override with IG_GRAPH_VERSION.
MAX_PAGES = 2                       # 2 x 50 posts per hashtag per poll; a capped sample is flagged as a lower bound
MIN_TERM_COUNT = 2                  # a word seen once is not a term
MAX_TERMS = 40
_WORD = re.compile(r"[^\W\d_]{4,}", re.UNICODE)
_TAG = re.compile(r"#([^\W_][\w]{1,99})", re.UNICODE)
# @handles, URLs and emails are creator identifiers: removed before any term is counted (#65)
_NOISE = re.compile(r"(?:https?://\S+|www\.\S+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+|@[\w.]+|\b[\w-]+(?:\.[a-z]{2,})+(?:/\S*)?)", re.IGNORECASE)
_STOP = set("this that with from have your what when just like they them then than been were will would about into more some over only very also their there here make made best today every after before good new love".split())


def parse_ts(s: str) -> datetime:
    """Graph timestamps look like 2026-12-04T05:12:11+0000. Returns naive UTC."""
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S%z").astimezone(timezone.utc).replace(tzinfo=None)


def extract_terms(captions: List[str], own_tag: str):
    """Counts of keywords and co-occurring hashtags. Captions are read here and dropped: only counts leave this function."""
    kw, tags = Counter(), Counter()
    own = own_tag.lower().lstrip("#")
    for c in captions:
        c = _NOISE.sub(" ", c or "")
        for t in {x.lower() for x in _TAG.findall(c)} - {own}:
            tags[t] += 1
        body = _TAG.sub(" ", c)
        for w in {x.lower() for x in _WORD.findall(body)} - _STOP:
            kw[w] += 1
    keep = lambda cnt: dict(sorted(((k, v) for k, v in cnt.items() if v >= MIN_TERM_COUNT), key=lambda kv: (-kv[1], kv[0]))[:MAX_TERMS])
    return keep(kw), keep(tags)


def valid_media(m: dict) -> bool:
    """A post is kept only with an id and a parseable timestamp. Bad rows are dropped here so they can never be stored."""
    try:
        return bool(m.get("id")) and bool(m.get("timestamp")) and parse_ts(m["timestamp"]) is not None
    except (ValueError, TypeError):
        return False


def build_signals(tag: str, media: List[dict], at: datetime, truncated: bool, hashtag_id: str) -> List[Signal]:
    """One poll of one hashtag -> labelled signals. Only fields the API documents are read; usernames are never available.
    A post that hides likes has no like_count: it is left out of the like mean (not counted as 0)."""
    key = "#" + tag.lower().lstrip("#")
    seen, uniq = set(), []
    for m in media:   # recent_media is a moving window: a post can show on two pages. Count each id once (#69).
        if valid_media(m) and m["id"] not in seen:
            seen.add(m["id"])
            uniq.append(m)
    media = uniq
    n = len(media)
    likes = [m["like_count"] for m in media if m.get("like_count") is not None]
    coms = [m["comments_count"] for m in media if m.get("comments_count") is not None]
    eng = [m["like_count"] + m["comments_count"] for m in media if m.get("like_count") is not None and m.get("comments_count") is not None]
    videos = sum(1 for m in media if m.get("media_type") == "VIDEO")
    kws, tags = extract_terms([m.get("caption") for m in media], tag)
    rows = [{"id": m["id"], "type": m.get("media_type"), "likes": m.get("like_count"), "comments": m.get("comments_count"),
             "posted_at": m["timestamp"], "permalink": m.get("permalink")} for m in media]
    base = {"source": "meta", "hashtag_id": hashtag_id, "window_hours": RECENT_MEDIA_WINDOW_HOURS, "truncated": truncated}
    sig = lambda name, typ, val, **ex: Signal(provider=PROVIDER_HASHTAG, keyword=key, metric_name=name, metric_type=typ, value=val,
                                              captured_at=at, extra={**base, **ex})
    out = [sig("sample_size", MetricType.MEASURED, float(n), media=rows, keywords=kws, hashtags=tags)]
    if n:
        out.append(sig("posts_per_hour_sampled", MetricType.ESTIMATE, n / RECENT_MEDIA_WINDOW_HOURS, lower_bound=truncated))
        out.append(sig("video_share_sampled", MetricType.DERIVED, videos / n, n=n))
    for name, vals in (("likes_mean_sampled", likes), ("comments_mean_sampled", coms), ("engagement_mean_sampled", eng)):
        if vals:
            out.append(sig(name, MetricType.DERIVED, sum(vals) / len(vals), n=len(vals), of_posts=n))
    return out


@register
class InstagramHashtagProvider(_InstagramBase):
    name = PROVIDER_HASHTAG
    display_name = "Instagram hashtags (sampled)"
    default_interval_minutes = 120
    terms_note = ("Instagram Graph API hashtag search (recent_media, 24h window, max 30 unique hashtags per 7 days). "
                  "Counts are samples, labelled estimate. No views, reach, usernames or caption text are stored.")

    def watchlist(self, env: Dict[str, str]) -> List[str]:
        """IG_WATCHLIST: comma separated hashtags, capped at Meta's 30 unique hashtags per 7 days."""
        tags = [t.strip().lower().lstrip("#") for t in (env.get("IG_WATCHLIST") or "").split(",")]
        return list(dict.fromkeys(t for t in tags if t))[:MAX_UNIQUE_HASHTAGS_PER_7D]

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        env = ctx.env
        tags = self.watchlist(env)
        if not tags:
            raise RuntimeError("IG_WATCHLIST is empty: set up to 30 hashtags to sample")
        version, user = env.get("IG_GRAPH_VERSION") or GRAPH_VERSION_DEFAULT, env["IG_USER_ID"]
        auth = {"Authorization": f"Bearer {env['IG_ACCESS_TOKEN']}"}   # never in the URL: it would reach logs
        at = datetime.utcnow().replace(minute=0, second=0, microsecond=0)
        signals: List[Signal] = []
        errors: List[str] = []
        saved_retries, ctx.http.retries = ctx.http.retries, 0   # a 429/403 must cost one request, not three (#67)
        try:
            return await self._poll(ctx, tags, version, user, auth, at, signals, errors)
        finally:
            ctx.http.retries = saved_retries

    async def _poll(self, ctx, tags, version, user, auth, at, signals, errors) -> CollectionResult:
        for tag in tags:
            try:
                found = (await ctx.http.get_json(f"{GRAPH}/{version}/ig_hashtag_search", params={"user_id": user, "q": tag}, headers=auth))
                hid = ((found or {}).get("data") or [{}])[0].get("id")
                if not hid:
                    errors.append(f"{tag}: no hashtag id")
                    continue
                media, after, truncated = [], None, False
                for page in range(MAX_PAGES):
                    params = {"user_id": user, "limit": MAX_PAGE_SIZE,
                              "fields": "id,media_type,like_count,comments_count,timestamp,permalink,caption"}
                    if after:
                        params["after"] = after
                    body = await ctx.http.get_json(f"{GRAPH}/{version}/{hid}/recent_media", params=params, headers=auth)
                    media += body.get("data") or []
                    after = ((body.get("paging") or {}).get("cursors") or {}).get("after") if (body.get("paging") or {}).get("next") else None
                    if not after:
                        break
                    truncated = page == MAX_PAGES - 1   # more pages exist beyond the cap
                signals += build_signals(tag, media, at, truncated, hid)
            except Exception as e:  # one bad hashtag must not lose the rest; HttpError text is already redacted
                errors.append(f"{tag}: {type(e).__name__}")
                if getattr(e, "status_code", None) in (400, 401, 403, 429):
                    break   # auth, permission or rate limit: stop, do not burn the 30-hashtag budget
        if not signals:
            raise RuntimeError("instagram hashtag poll returned nothing: " + "; ".join(errors[:3]))
        return CollectionResult(signals=signals)


@register
class InstagramAudioProvider(_InstagramBase):
    name = PROVIDER_AUDIO
    display_name = "Instagram trending audio"
    default_interval_minutes = 180
    terms_note = ("Instagram Audio API (GET /ig_audio, Facebook Login). Stores audio id, title, artist and trending rank "
                  "history. Usage counts are not exposed by the API and are never shown.")
