import asyncio
from datetime import datetime
from pathlib import Path

import httpx
import pytest

from app.core import instagram as ig
from app.db.models import IgAudio, IgAudioRankObs, SignalRow
from app.db.repository import save_result
from app.providers.base import CollectContext, ProviderStatus
from app.providers.dto import CollectionResult, MetricType
from app.providers.http import HttpClient
from app.providers.impl import instagram_audio_kabo as kb
from app.providers.registry import discover, get_provider
from app.services.instagram_audio import sync_audio

discover()
PAGE = (Path(__file__).parent / "fixtures" / "kabo_trending_audio.html").read_text()
NOW = datetime(2026, 12, 4, 6, 0)


async def _ns(_):
    return None


def ctx(handler):
    return CollectContext(http=HttpClient(transport=httpx.MockTransport(handler), sleep=_ns))


def test_parse_count():
    assert kb.parse_count("4.6M") == 4_600_000 and kb.parse_count("+126.4K") == 126_400 and kb.parse_count("4.0%") == 4.0
    assert kb.parse_count("1,5K") == 1500 and kb.parse_count("Sound hidden") is None and kb.parse_count(None) is None


def test_open_rows_only_and_hidden_rows_never_parsed():
    rows = kb.parse_open_rows(PAGE)
    assert [r["rank"] for r in rows] == [1, 2, 3, 4, 5]
    assert rows[0]["title"] == "Dilruba Dilnasheen" and rows[0]["reels_using"] == 4_600_000 and rows[0]["new_24h"] == 126_400
    assert rows[0]["top_reel_median_views"] == 6_400_000 and rows[0]["like_rate_pct"] == 4.0
    assert rows[0]["audio_id"] == "1799683331046718"
    assert "hidden" not in str(rows).lower()


def test_signals_are_labelled_and_scoped():
    sigs = kb.build_signals(PAGE, NOW)
    by = {}
    for s in sigs:
        by.setdefault(s.metric_name, []).append(s)
    assert len(by["audio_rank"]) == 20 and all(s.metric_type == MetricType.MEASURED for s in by["audio_rank"])
    for m in ("audio_reels_using", "audio_new_24h", "audio_top_reel_median_views", "audio_top_reel_like_rate"):
        assert len(by[m]) == 5 and all(s.metric_type == MetricType.ESTIMATE for s in by[m])
    assert all(ig.METRICS[m][0] == by[m][0].metric_type.value for m in by)
    assert all(s.provider == ig.PROVIDER_AUDIO_KABO and s.extra["third_party"] and s.captured_at == datetime(2026, 12, 4, 0, 25) for s in sigs)
    counted = {s.keyword for m in by if m != "audio_rank" for s in by[m]}
    assert len(counted) == 5  # no counts for ranks 6 to 20, hidden rows are never joined to names


def test_stale_or_changed_layout_is_refused(monkeypatch):
    from datetime import timedelta
    monkeypatch.setattr(kb, "MAX_SNAPSHOT_AGE", timedelta(hours=72))
    with pytest.raises(RuntimeError, match="stale"):
        kb.build_signals(PAGE, datetime(2026, 12, 9))
    with pytest.raises(RuntimeError, match="snapshot time"):
        kb.build_signals("<html></html>", NOW)
    with pytest.raises(RuntimeError, match="no parseable"):
        kb.build_signals(PAGE.replace("ItemList", "Other").replace('class="audio-board__title"', 'class="x"'), NOW)


def test_provider_status_off_by_default():
    p = get_provider(ig.PROVIDER_AUDIO_KABO)
    assert p.status({}) == ProviderStatus.UNAVAILABLE and p.status({"INSTAGRAM_AUDIO_KABO_ENABLED": "1"}) == ProviderStatus.AVAILABLE
    for off in ("false", "0", "no"):
        assert p.status({"INSTAGRAM_AUDIO_KABO_ENABLED": off}) != ProviderStatus.AVAILABLE


def _handler(robots, hits):
    def h(req):
        hits.append(req.url.path)
        if req.url.path == "/robots.txt":
            return httpx.Response(robots[0], text=robots[1])
        return httpx.Response(200, text=PAGE)
    return h


def run(c):
    return asyncio.run(c)


@pytest.fixture(autouse=True)
def _frozen_fixture_age(monkeypatch):
    from datetime import timedelta
    monkeypatch.setattr(kb, "MAX_SNAPSHOT_AGE", timedelta(days=36500))  # the fixture is a dated snapshot


def test_collect_checks_robots_then_fetches_one_page():
    hits = []
    res = run(get_provider(ig.PROVIDER_AUDIO_KABO).collect(ctx(_handler((200, "User-agent: *\nDisallow: /api/\n"), hits))))
    assert hits == ["/robots.txt", "/tools/trending-instagram-audio"] and res.signals


def test_collect_honours_robots_disallow_and_fails_closed():
    p = get_provider(ig.PROVIDER_AUDIO_KABO)
    hits = []
    with pytest.raises(RuntimeError, match="disallows"):
        run(p.collect(ctx(_handler((200, "User-agent: *\nDisallow: /tools/\n"), hits))))
    assert hits == ["/robots.txt"]
    hits = []
    with pytest.raises(RuntimeError, match="robots"):
        run(p.collect(ctx(_handler((503, "x"), hits))))
    assert "/tools/trending-instagram-audio" not in hits
    assert run(p.collect(ctx(_handler((404, ""), []))))  # no robots.txt: allowed


def test_sync_audio_is_idempotent_and_keeps_source(db):
    save_result(db, CollectionResult(signals=kb.build_signals(PAGE, NOW)))
    first = sync_audio(db)
    assert first == {"audio": 20, "rank_obs": 20}
    assert sync_audio(db) == {"audio": 0, "rank_obs": 0}
    assert db.query(IgAudioRankObs).filter(IgAudioRankObs.source == "kabo").count() == 20
    top = db.query(IgAudio).filter(IgAudio.ig_audio_id == "1799683331046718").one()
    assert top.title == "Dilruba Dilnasheen" and top.artist.startswith("Rito Riba")
    assert db.query(SignalRow).filter(SignalRow.metric_name == "audio_new_24h").count() == 5


def test_fixture_really_contains_locked_rows_and_they_are_skipped():
    assert PAGE.count("audio-board__locked") == 3 and "hidden until you sign in" in PAGE and "audio-board__wall-row" in PAGE
    # locked rows carry numbers; none of them may reach the output
    for secret in ("464.7K", "1.2M", "2.6M"):
        assert secret in PAGE
    rows = kb.parse_open_rows(PAGE)
    assert [r["rank"] for r in rows] == [1, 2, 3, 4, 5]
    values = {s.value for s in kb.build_signals(PAGE, NOW)}
    assert not values & {464_700.0, 9_800.0, 1_200_000.0, 9_400.0, 2_600_000.0, 9_200.0}


def test_lock_guard_wins_even_if_a_locked_row_shows_a_title():
    page = PAGE.replace('class="audio-board__locked"', 'class="audio-board__locked"').replace(
        '<span aria-hidden="true" class="audio-board__redacted audio-board__title">', '<strong class="audio-board__title">Leaked</strong><span class="audio-board__redacted audio-board__title">', 1)
    assert "Leaked" in page and all(r["title"] != "Leaked" for r in kb.parse_open_rows(page))


def test_negative_growth_is_clamped_to_zero():
    page = PAGE.replace("+126.4K", "-3.0K", 1)
    sig = [s for s in kb.build_signals(page, NOW) if s.metric_name == "audio_new_24h" and s.keyword.startswith("Dilruba")][0]
    assert sig.value == 0.0
