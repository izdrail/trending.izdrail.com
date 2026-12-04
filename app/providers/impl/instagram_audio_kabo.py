"""kabo.sh trending Instagram audio (U4b). One polite request a day against a public, server-rendered page.

Scope is deliberately strict:
  * Rows 1 to 5 are open on the page: title, artists, Reels using the sound, 24h growth, top-reel views, like rate.
    All of those are stored as ESTIMATE (a third party's observed sample, not Instagram's chart).
  * The JSON-LD list carries 20 names and artists in rank order: stored as rank history only (rank, no counts).
  * Rows 6+ show counts with the sound name hidden behind a sign-in. We never match hidden rows to names and never
    parse their numbers.
robots.txt is read before every run and honoured (fail closed on errors other than 404). Cover art is never fetched or
stored. Terms checked 4 Dec 2026: no scraping clause; see docs/instagram.md."""
from __future__ import annotations

import html
import json
import re
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional
from urllib.robotparser import RobotFileParser

from app.core.instagram import PROVIDER_AUDIO_KABO, flag_on
from app.providers.base import Capabilities, CollectContext, Provider, ProviderStatus
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.http import HttpError
from app.providers.registry import register

PAGE = "https://kabo.sh/tools/trending-instagram-audio"
ROBOTS = "https://kabo.sh/robots.txt"
MAX_SNAPSHOT_AGE = timedelta(hours=72)
_NUM = re.compile(r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*([KMB]?)\s*%?\s*$", re.I)
_MULT = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}
_TAG = re.compile(r"<[^>]+>")
_AUDIO_ID = re.compile(r"/reels/audio/(\d+)/?")


def parse_count(text: Optional[str]) -> Optional[float]:
    """'4.6M' -> 4600000, '+126.4K' -> 126400, '4.0%' -> 4.0. None when it is not a number."""
    m = _NUM.match(text or "")
    if not m:
        return None
    return float(m.group(1).replace(",", ".")) * _MULT[m.group(2).upper()]


def _clean(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", re.sub(r"<!--.*?-->", "", fragment)))).strip()


def _cell(row: str, cls: str) -> Optional[str]:
    m = re.search(rf'<td class="audio-board__{cls}"[^>]*>(.*?)</td>', row, re.S)
    return m.group(1) if m else None


def parse_snapshot_time(page: str) -> Optional[datetime]:
    m = re.search(r"Counts were read.*?<time[^>]*dateTime=\"([^\"]+)\"", page, re.S)
    if not m:
        return None
    d = datetime.fromisoformat(m.group(1).replace("Z", "+00:00"))
    return d.astimezone(timezone.utc).replace(tzinfo=None, second=0, microsecond=0)


def parse_ranked_names(page: str) -> List[dict]:
    """The 20 names from the page's schema.org ItemList (rank order). Names, artists and audio ids only."""
    for raw in re.findall(r'<script type="application/ld\+json">(.*?)</script>', page, re.S):
        try:
            data = json.loads(raw)
        except ValueError:
            continue
        for node in (data.get("@graph") if isinstance(data, dict) and "@graph" in data else [data]):
            if isinstance(node, dict) and node.get("@type") == "ItemList":
                out = []
                for it in node.get("itemListElement") or []:
                    item = it.get("item") or {}
                    if not item.get("name"):
                        continue
                    m = _AUDIO_ID.search(item.get("url") or "")
                    out.append({"rank": int(it.get("position") or len(out) + 1), "title": item["name"],
                                "artist": (item.get("byArtist") or {}).get("name") or "",
                                "audio_id": m.group(1) if m else None})
                return out
    return []


_LOCK_MARKERS = ("audio-board__locked", "audio-board__wall-row", "audio-board__redacted", "hidden until you sign in", "🔒")


def _is_locked(attrs: str, row: str) -> bool:
    """Hard guard: any row carrying a sign-in lock marker is never parsed, whatever else it contains."""
    blob = attrs + row
    return any(m in blob for m in _LOCK_MARKERS)


def parse_open_rows(page: str) -> List[dict]:
    """Only the rows whose sound name is shown. Locked rows (name hidden behind sign-in) are skipped entirely."""
    out = []
    for attrs, row in re.findall(r"<tr([^>]*)>(.*?)</tr>", page, re.S):
        if _is_locked(attrs, row):
            continue
        title = re.search(r'class="audio-board__title">(.*?)</strong>', row, re.S)
        if not title:
            continue
        rank = parse_count(_clean(_cell(row, "rank") or ""))
        link = re.search(r'href="([^"]*?/reels/audio/(\d+)/?)"', row)
        growth = _cell(row, "growth") or ""
        out.append({
            "rank": int(rank) if rank else None, "title": _clean(title.group(1)),
            "artist": _clean(_cell(row, "artist") or ""),
            "reels_using": parse_count(_clean(_cell(row, "count") or "")),
            "new_24h": parse_count(_clean(re.sub(r"<small.*?</small>", "", growth, flags=re.S))),
            "top_reel_median_views": parse_count(_clean(_cell(row, "sample") or "")),
            "like_rate_pct": parse_count(_clean(_cell(row, "like") or "")),
            "audio_id": link.group(2) if link else None,
        })
    return [r for r in out if r["rank"]]


def build_signals(page: str, now: Optional[datetime] = None) -> List[Signal]:
    at = parse_snapshot_time(page)
    if at is None:
        raise RuntimeError("kabo page has no snapshot time; layout changed, refusing to guess")
    if (now or datetime.utcnow()) - at > MAX_SNAPSHOT_AGE:
        raise RuntimeError(f"kabo snapshot is stale ({at.isoformat()}Z); not recording it as current")
    names = parse_ranked_names(page)
    open_rows = {r["rank"]: r for r in parse_open_rows(page)}
    if not names and not open_rows:
        raise RuntimeError("kabo page had no parseable sounds; layout changed")
    sigs: List[Signal] = []

    def base(title, artist, audio_id, rank):
        key = f"{title} - {artist}"[:300] if artist else title[:300]
        url = f"https://www.instagram.com/reels/audio/{audio_id}/" if audio_id else None
        extra = {"artist": artist, "source": "kabo", "third_party": True, "ig_audio_id": audio_id}
        return key, url, extra

    for n in names:
        key, url, extra = base(n["title"], n["artist"], n["audio_id"], n["rank"])
        sigs.append(Signal(provider=PROVIDER_AUDIO_KABO, keyword=key, metric_name="audio_rank", metric_type=MetricType.MEASURED,
                           value=float(n["rank"]), captured_at=at, geo=None, category="entertainment", source_url=url,
                           extra={**extra, "lower_is_better": True}))
    for rank, r in sorted(open_rows.items()):
        key, url, extra = base(r["title"], r["artist"], r["audio_id"], rank)
        for metric, val in (("audio_reels_using", r["reels_using"]), ("audio_new_24h", r["new_24h"]),
                            ("audio_top_reel_median_views", r["top_reel_median_views"]),
                            ("audio_top_reel_like_rate", r["like_rate_pct"])):
            if val is not None:
                if metric == "audio_new_24h":
                    val = max(0.0, val)  # a decline is not a growth figure: negative values are clamped to 0, as kabo documents
                sigs.append(Signal(provider=PROVIDER_AUDIO_KABO, keyword=key, metric_name=metric, metric_type=MetricType.ESTIMATE,
                                   value=val, captured_at=at, geo=None, category="entertainment", source_url=url, extra=extra))
        if not names:  # rank still known from the table when the JSON-LD list is missing
            sigs.append(Signal(provider=PROVIDER_AUDIO_KABO, keyword=key, metric_name="audio_rank", metric_type=MetricType.MEASURED,
                               value=float(rank), captured_at=at, geo=None, category="entertainment", source_url=url,
                               extra={**extra, "lower_is_better": True}))
    return sigs


async def robots_allows(http, url: str = PAGE, agent: Optional[str] = None) -> bool:
    """Fail closed: only a 404 (no robots.txt) counts as allowed without reading rules."""
    try:
        text = await http.get_text(ROBOTS)
    except HttpError as e:
        if e.status_code == 404:
            return True
        raise RuntimeError(f"could not read kabo robots.txt ({e}); not fetching") from e
    rp = RobotFileParser()
    rp.parse(text.splitlines())
    return rp.can_fetch(agent or getattr(http, "user_agent", "*"), url) and rp.can_fetch("*", url)


@register
class InstagramAudioKaboProvider(Provider):
    name = PROVIDER_AUDIO_KABO
    display_name = "Instagram audio (kabo.sh sample)"
    capabilities = Capabilities(social=True, trending=True)
    default_interval_minutes = 720   # the board refreshes about daily; twice a day is polite and catches late snapshots
    required_env = ("INSTAGRAM_AUDIO_KABO_ENABLED",)
    terms_note = ("Third-party observed sample from kabo.sh (public page, robots.txt honoured, no sign-in content). "
                  "Rows 1 to 5: Reels using the sound, 24h growth, top-reel views, like rate, all labelled estimate. "
                  "Ranks 1 to 20: names and rank history only. Not Instagram's own chart.")

    def status(self, env, enabled: bool = True):
        if not flag_on(env.get("INSTAGRAM_AUDIO_KABO_ENABLED")):
            return ProviderStatus.UNAVAILABLE if enabled else ProviderStatus.DISABLED
        return super().status({**env, "INSTAGRAM_AUDIO_KABO_ENABLED": "1"}, enabled)

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        if not await robots_allows(ctx.http):
            raise RuntimeError("kabo robots.txt disallows the page; not fetching")
        page = await ctx.http.get_text(PAGE)
        return CollectionResult(signals=build_signals(page))
