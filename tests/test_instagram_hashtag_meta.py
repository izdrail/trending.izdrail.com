import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path

import httpx
import pytest

from app.core import instagram as ig
from app.db.models import IgHashtag, IgMediaObs, IgTerm
from app.db.repository import save_result
from app.providers.base import CollectContext, ProviderStatus
from app.providers.http import HttpClient
from app.providers.impl import instagram as ii
from app.providers.registry import discover, get_provider
from app.services.instagram_media import sync_media

discover()
FX = json.loads((Path(__file__).parent / "fixtures" / "ig_hashtag_recent_media.json").read_text())
ENV = {"INSTAGRAM_ENABLED": "1", "IG_ACCESS_TOKEN": "TOKEN-SECRET-XYZ", "IG_USER_ID": "17841400000000", "IG_WATCHLIST": "#Fitness, gym"}
AT = datetime(2026, 12, 4, 8)


async def _ns(_):
    return None


def run(c):
    return asyncio.run(c)


def ctx(handler, env=ENV):
    return CollectContext(http=HttpClient(transport=httpx.MockTransport(handler), sleep=_ns), env=env)


def api(calls):
    def h(req):
        calls.append(req)
        p = req.url.path
        if p.endswith("/ig_hashtag_search"):
            return httpx.Response(200, json=FX["search"])
        if req.url.params.get("after"):
            return httpx.Response(200, json=FX["page2"])
        return httpx.Response(200, json=FX["page1"])
    return h


def test_build_signals_labels_and_hidden_likes():
    media = FX["page1"]["data"] + FX["page2"]["data"]
    sigs = ii.build_signals("Fitness", media, AT, False, "178")
    by = {s.metric_name: s for s in sigs}
    assert by["sample_size"].metric_type.value == "measured" and by["sample_size"].value == 8
    assert by["posts_per_hour_sampled"].metric_type.value == "estimate" and by["posts_per_hour_sampled"].value == 8 / 24
    assert by["video_share_sampled"].value == 4 / 8 and by["video_share_sampled"].metric_type.value == "derived"
    assert by["likes_mean_sampled"].extra["n"] == 7 and by["likes_mean_sampled"].extra["of_posts"] == 8  # the hidden-likes post is not a 0
    assert by["likes_mean_sampled"].value == (120 + 45 + 30 + 300 + 12 + 210 + 95) / 7
    for s in sigs:
        assert ig.METRICS[s.metric_name][0] == s.metric_type.value
    assert {"views", "reach", "followers", "username", "caption"}.isdisjoint(json.dumps([s.extra for s in sigs]).lower().replace('"permalink"', ""))


def test_terms_keep_counts_not_captions():
    media = FX["page1"]["data"] + FX["page2"]["data"]
    kws, tags = ii.extract_terms([m["caption"] for m in media], "fitness")
    assert kws["kettlebell"] == 4 and tags["kettlebell"] == 3 and tags["gym"] == 2 and "fitness" not in tags
    assert all(v >= 2 for v in kws.values())
    blob = json.dumps(ii.build_signals("fitness", media, AT, False, "1")[0].extra)
    assert "Kettlebell swings are the best finisher" not in blob and "New PR today" not in blob


def test_collect_paginates_by_cursor_token_only_in_header_and_watchlist_cap():
    calls = []
    res = run(get_provider(ig.PROVIDER_HASHTAG).collect(ctx(api(calls))))
    assert {s.keyword for s in res.signals} == {"#fitness", "#gym"}
    searches = [c for c in calls if c.url.path.endswith("/ig_hashtag_search")]
    assert len(searches) == 2 and len(calls) == 2 * 3  # search + 2 pages per tag
    for c in calls:
        assert c.headers["authorization"] == "Bearer TOKEN-SECRET-XYZ"
        assert "TOKEN-SECRET" not in str(c.url) and "access_token" not in str(c.url)
    paged = [c for c in calls if c.url.params.get("after")]
    assert paged and all(c.url.params["after"] == "QVFJ" for c in paged)  # cursor used, the token-bearing `next` URL is never followed
    assert all(c.url.params["user_id"] == "17841400000000" for c in calls)
    p = get_provider(ig.PROVIDER_HASHTAG)
    assert len(p.watchlist({"IG_WATCHLIST": ",".join(f"t{i}" for i in range(50))})) == ig.MAX_UNIQUE_HASHTAGS_PER_7D


def test_truncated_sample_is_flagged_lower_bound():
    def h(req):
        if req.url.path.endswith("/ig_hashtag_search"):
            return httpx.Response(200, json=FX["search"])
        return httpx.Response(200, json=FX["page1"])   # always has a next page
    res = run(get_provider(ig.PROVIDER_HASHTAG).collect(ctx(h, {**ENV, "IG_WATCHLIST": "fitness"})))
    ph = next(s for s in res.signals if s.metric_name == "posts_per_hour_sampled")
    assert ph.extra["truncated"] is True and ph.extra["lower_bound"] is True


def test_empty_watchlist_and_auth_failure_stop():
    with pytest.raises(RuntimeError, match="IG_WATCHLIST"):
        run(get_provider(ig.PROVIDER_HASHTAG).collect(ctx(api([]), {**ENV, "IG_WATCHLIST": ""})))
    calls = []

    def denied(req):
        calls.append(req)
        return httpx.Response(403, json={"error": {"message": "permission"}})
    with pytest.raises(RuntimeError, match="nothing"):
        run(get_provider(ig.PROVIDER_HASHTAG).collect(ctx(denied)))
    assert len(calls) == 1  # stopped at the first 403, no more hashtags spent


def test_error_text_never_contains_token(caplog):
    caplog.set_level(logging.INFO)

    def boom(req):
        return httpx.Response(500, text="x")
    with pytest.raises(RuntimeError) as e:
        run(get_provider(ig.PROVIDER_HASHTAG).collect(ctx(boom)))
    assert "TOKEN-SECRET" not in str(e.value) and "TOKEN-SECRET" not in caplog.text


def test_status_stays_off_without_flag_and_token():
    p = get_provider(ig.PROVIDER_HASHTAG)
    assert p.status({}) == ProviderStatus.UNAVAILABLE
    assert p.status({k: ENV[k] for k in ("INSTAGRAM_ENABLED", "IG_ACCESS_TOKEN", "IG_USER_ID")}) == ProviderStatus.AVAILABLE


def test_sync_media_idempotent_no_creator_fields(db):
    media = FX["page1"]["data"] + FX["page2"]["data"]
    save_result(db, __import__("app.providers.dto", fromlist=["CollectionResult"]).CollectionResult(signals=ii.build_signals("fitness", media, AT, False, "178")))
    first = sync_media(db)
    assert first["hashtags"] == 1 and first["media_obs"] == 8 and first["terms"] > 0
    assert sync_media(db) == {"hashtags": 0, "media_obs": 0, "terms": 0}
    h = db.query(IgHashtag).one()
    assert h.name == "fitness" and h.status == "watchlist" and h.ig_hashtag_id == "178"
    hidden = db.query(IgMediaObs).filter(IgMediaObs.like_count.is_(None)).count()
    assert hidden == 1  # hidden likes stay NULL
    assert {c.name for c in IgMediaObs.__table__.columns}.isdisjoint({"username", "caption", "views", "reach"})
    assert db.query(IgTerm).filter(IgTerm.term == "kettlebell", IgTerm.kind == "keyword").one().count == 4


def test_mentions_urls_emails_never_become_terms():
    caps = ["Great session with @sarahjenkinsofficial and coach/mike see https://example.com/x?a=1 email me@gym.co kettlebell kettlebell",
            "thanks @sarahjenkinsofficial www.shop.fit/deal kettlebell kettlebell contact coach@gym.co"]
    kws, tags = ii.extract_terms(caps, "fitness")
    assert "kettlebell" in kws
    blob = json.dumps([kws, tags])
    for bad in ("sarah", "jenkins", "example", "gym.co", "shop", "deal", "coach@"):
        assert bad not in blob


def test_malformed_timestamp_is_dropped_and_sync_survives(db):
    media = [dict(FX["page1"]["data"][0]), dict(FX["page1"]["data"][1], timestamp="not-a-date"), dict(FX["page1"]["data"][2], timestamp=None)]
    sigs = ii.build_signals("fitness", media, AT, False, "178")
    assert sigs[0].value == 1 and len(sigs[0].extra["media"]) == 1
    from app.providers.dto import CollectionResult
    save_result(db, CollectionResult(signals=sigs))
    assert sync_media(db)["media_obs"] == 1


def test_429_costs_one_request_and_retries_restored():
    calls = []

    def h(req):
        calls.append(req)
        return httpx.Response(429, json={})
    c = ctx(h)
    before = c.http.retries
    with pytest.raises(RuntimeError):
        run(get_provider(ig.PROVIDER_HASHTAG).collect(c))
    assert len(calls) == 1 and c.http.retries == before


def test_post_repeated_across_pages_counted_once_and_sync_survives(db):
    dup = dict(FX["page1"]["data"][0])
    media = FX["page1"]["data"] + [dup] + FX["page2"]["data"]
    sigs = ii.build_signals("fitness", media, AT, False, "178")
    assert sigs[0].value == 8 and len(sigs[0].extra["media"]) == 8
    from app.providers.dto import CollectionResult
    save_result(db, CollectionResult(signals=sigs))
    assert sync_media(db)["media_obs"] == 8
    assert sync_media(db)["media_obs"] == 0


def test_sync_handles_duplicate_ids_already_stored_in_a_signal(db):
    media = FX["page1"]["data"]
    sigs = ii.build_signals("fitness", media, AT, False, "178")
    sigs[0].extra["media"] = sigs[0].extra["media"] + [dict(sigs[0].extra["media"][0])]   # an old signal written before the fix
    from app.providers.dto import CollectionResult
    save_result(db, CollectionResult(signals=sigs))
    assert sync_media(db)["media_obs"] == 5


def test_graph_version_default_and_override():
    seen = []

    def h(req):
        seen.append(req.url.path)
        if req.url.path.endswith("/ig_hashtag_search"):
            return httpx.Response(200, json=FX["search"])
        return httpx.Response(200, json=FX["page2"])
    run(get_provider(ig.PROVIDER_HASHTAG).collect(ctx(h, {**ENV, "IG_WATCHLIST": "fitness"})))
    assert seen[0].startswith("/v25.0/")
    seen.clear()
    run(get_provider(ig.PROVIDER_HASHTAG).collect(ctx(h, {**ENV, "IG_WATCHLIST": "fitness", "IG_GRAPH_VERSION": "v26.0"})))
    assert seen[0].startswith("/v26.0/")
