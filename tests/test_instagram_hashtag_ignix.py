import asyncio
from datetime import datetime
from pathlib import Path

import httpx
import pytest

from app.core import instagram as ig
from app.db.repository import save_result
from app.providers.base import CollectContext, ProviderStatus
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.http import HttpClient
from app.providers.impl import instagram_hashtag_ignix as ix
from app.providers.registry import discover, get_provider
from app.services import trends_query as tq
from app.services.instagram_hashtags import weekly_growth

discover()
FX = Path(__file__).parent / "fixtures"
CAT = (FX / "ignix_fitness.html").read_text()
INDEX = (FX / "ignix_index.html").read_text()


async def _ns(_):
    return None


def run(c):
    return asyncio.run(c)


def test_parse_table_week_and_categories():
    rows = ix.parse_hashtag_table(CAT)
    assert [r["name"] for r in rows][:3] == ["fitness", "gym", "workout"] and rows[0]["posts"] == 577_900_000 and rows[0]["size"] == "Huge"
    assert ix.parse_week(CAT) == datetime(2026, 11, 30)
    slugs = ix.parse_category_slugs(INDEX)
    assert "fitness" in slugs and not any(s[:2] == "20" for s in slugs)


def test_signals_labels_category_and_no_creator_data():
    sigs = ix.build_signals("fitness", CAT)
    assert {s.metric_name for s in sigs} == {"hashtag_posts_total", "hashtag_rank_fitness"}
    totals = [s for s in sigs if s.metric_name == "hashtag_posts_total"]
    assert all(s.metric_type == MetricType.ESTIMATE and s.extra["third_party"] and s.category == "health" for s in totals)
    assert all(s.metric_type == MetricType.MEASURED for s in sigs if s.metric_name.startswith("hashtag_rank_"))
    assert ig.METRICS["hashtag_posts_total"][0] == "estimate" and ig.HASHTAG_RANK_PREFIX == "hashtag_rank_"
    blob = " ".join(f"{s.keyword} {s.extra} {s.source_url}" for s in sigs)
    assert "lia_claro98" not in blob and "followers" not in blob and "LEG DAY" not in blob  # viral-reels section never read
    assert {s.captured_at for s in sigs} == {datetime(2026, 11, 30)}


def test_layout_change_fails_loudly():
    with pytest.raises(RuntimeError, match="Updated"):
        ix.build_signals("fitness", CAT.replace("Updated", "Changed"))
    with pytest.raises(RuntimeError, match="no hashtag rows"):
        ix.build_signals("fitness", "<p>Updated November 30, 2026</p>")


def test_provider_off_by_default_and_flag_parsing():
    p = get_provider(ig.PROVIDER_HASHTAG_IGNIX)
    assert p.status({}) == ProviderStatus.UNAVAILABLE
    assert p.status({"INSTAGRAM_HASHTAG_IGNIX_ENABLED": "1"}) == ProviderStatus.AVAILABLE
    assert p.status({"INSTAGRAM_HASHTAG_IGNIX_ENABLED": "false"}) != ProviderStatus.AVAILABLE
    assert "override" in p.terms_note.lower() and p.default_interval_minutes == 10080


def _ctx(handler):
    return CollectContext(http=HttpClient(transport=httpx.MockTransport(handler), sleep=_ns))


def test_collect_robots_first_spaced_requests_and_stops_on_block():
    paths = []

    def h(req):
        paths.append(req.url.path)
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /\nDisallow: /api\n")
        if req.url.path == "/trends/hashtags/instagram":
            return httpx.Response(200, text=INDEX)
        return httpx.Response(200, text=CAT)
    res = run(get_provider(ig.PROVIDER_HASHTAG_IGNIX).collect(_ctx(h)))
    assert paths[0] == "/robots.txt" and paths[1] == "/trends/hashtags/instagram" and len(paths) == 2 + 13
    assert res.signals

    paths.clear()

    def blocked(req):
        paths.append(req.url.path)
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        if req.url.path == "/trends/hashtags/instagram":
            return httpx.Response(200, text=INDEX)
        return httpx.Response(429, text="slow down") if len(paths) > 4 else httpx.Response(200, text=CAT)
    res = run(get_provider(ig.PROVIDER_HASHTAG_IGNIX).collect(_ctx(blocked)))
    assert len(paths) < 2 + 13 and res.signals  # stopped at the first 429, kept what it had


def test_robots_disallow_means_no_fetch():
    paths = []

    def h(req):
        paths.append(req.url.path)
        return httpx.Response(200, text="User-agent: *\nDisallow: /trends\n")
    with pytest.raises(RuntimeError, match="disallows"):
        run(get_provider(ig.PROVIDER_HASHTAG_IGNIX).collect(_ctx(h)))
    assert paths == ["/robots.txt"]


def _week(db, day, totals):
    sigs = [Signal(provider=ig.PROVIDER_HASHTAG_IGNIX, keyword=f"#{n}", metric_name="hashtag_posts_total", metric_type=MetricType.ESTIMATE,
                   value=v, captured_at=datetime(2026, 11, day), category="health") for n, v in totals.items()]
    save_result(db, CollectionResult(signals=sigs))


def test_weekly_growth_is_derived_needs_two_weeks_and_flags_rounding(db):
    _week(db, 23, {"fitness": 577_000_000.0, "newtag": 1_000_000.0})
    assert weekly_growth(db) == []  # one week is not growth
    _week(db, 30, {"fitness": 577_900_000.0, "newtag": 1_500_000.0})
    rows = {r["hashtag"]: r for r in weekly_growth(db)}
    assert rows["#newtag"]["growth_pct"] == 50.0 and rows["#newtag"]["reliable"] is True and rows["#newtag"]["metric_type"] == "derived"
    assert rows["#fitness"]["delta"] == 900_000.0 and rows["#fitness"]["weeks"] == 2
    assert list(rows)[0] == "#newtag" or weekly_growth(db)[0]["hashtag"] == "#newtag"  # fastest growth first, not biggest
    assert weekly_growth(db, category="finance") == []


def test_evergreen_totals_stay_out_of_general_trending(db):
    _week(db, 30, {"fitness": 577_900_000.0})
    from app.services.rollup import rollup_recent
    rollup_recent(db, datetime(2026, 12, 1))
    assert all(t["topic"] != "fitness" for t in tq.ranked_topics(db, "12m", None, None, "trending", 50, datetime(2026, 12, 1)))


def test_429_costs_exactly_one_request_and_retries_restored():
    paths = []

    def h(req):
        paths.append(req.url.path)
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        if req.url.path == "/trends/hashtags/instagram":
            return httpx.Response(200, text=INDEX)
        return httpx.Response(429, headers={"retry-after": "60"}, text="slow")
    ctx = _ctx(h)
    before = ctx.http.retries
    with pytest.raises(RuntimeError):
        run(get_provider(ig.PROVIDER_HASHTAG_IGNIX).collect(ctx))
    assert len(paths) == 3 and ctx.http.retries == before


def test_rounding_step_scales_for_billions():
    from app.services.instagram_hashtags import _step
    assert _step(1_200_000_000) == 100_000_000 and _step(577_900_000) == 100_000 and _step(244_000) == 1_000
