from datetime import datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from app.core import instagram as ig
from app.db.repository import save_result
from app.factory import create_app
from app.providers.dto import CollectionResult, MetricType, Signal
from app.providers.impl import instagram_audio_kabo as kb
from app.services.instagram_audio import sync_audio

PAGE = (Path(__file__).parent / "fixtures" / "kabo_trending_audio.html").read_text()
from app.providers.registry import discover

discover()
NOW = datetime.utcnow().replace(minute=0, second=0, microsecond=0)
TOP = "1799683331046718"


def kabo(when):
    """Fixture signals re-stamped to `when` (the page carries its own fixed date, which would age out of the range filter)."""
    out = []
    for g in kb.build_signals(PAGE, NOW):
        d = g.model_copy(update={"captured_at": when}) if hasattr(g, "model_copy") else g.copy(update={"captured_at": when})
        out.append(d)
    return out


def client():
    return TestClient(create_app(start_scheduler=False))


def ig_week(db, when, totals, cat="health"):
    sigs = []
    for i, (n, v) in enumerate(totals.items(), 1):
        sigs.append(Signal(provider=ig.PROVIDER_HASHTAG_IGNIX, keyword=f"#{n}", metric_name="hashtag_posts_total", metric_type=MetricType.ESTIMATE,
                           value=v, captured_at=when, category=cat, extra={"size": "Huge"}))
        sigs.append(Signal(provider=ig.PROVIDER_HASHTAG_IGNIX, keyword=f"#{n}", metric_name="hashtag_rank_fitness", metric_type=MetricType.MEASURED,
                           value=float(i), captured_at=when, category=cat))
    save_result(db, CollectionResult(signals=sigs))


def assert_labelled(node):
    """Every dict with a 'value' key is a labelled number; unavailable ones carry a reason and no value."""
    if isinstance(node, dict):
        if "value" in node and "type" in node:
            assert node["type"] in ("measured", "estimate", "derived", "unavailable")
            if node["type"] == "unavailable":
                assert node["value"] is None and node["reason"]
            else:
                assert node["value"] is not None and "source" in node
        for v in node.values():
            assert_labelled(v)
    elif isinstance(node, list):
        for v in node:
            assert_labelled(v)


def test_empty_states_are_honest(db):
    c = client()
    for path in ("audio", "hashtags"):
        r = c.get(f"/api/v2/instagram/{path}").json()
        assert r["data"]["items"] == [] and r["meta"]["coverage"]["state"] == "empty"
    for path in ("reels", "topics"):
        r = c.get(f"/api/v2/instagram/{path}").json()
        assert r["data"]["items"] == [] and r["meta"]["coverage"]["state"] == "needs_credentials"
    ov = c.get("/api/v2/instagram/overview").json()["data"]["sections"]
    assert set(ov) == {"audio", "reels", "hashtags", "topics"}


def test_audio_list_detail_and_labels(db):
    save_result(db, CollectionResult(signals=kabo(NOW)))
    sync_audio(db)
    c = client()
    r = c.get("/api/v2/instagram/audio").json()
    items = r["data"]["items"]
    assert len(items) == 20 and items[0]["rank"]["value"] == 1 and items[0]["rank"]["type"] == "measured" and items[0]["rank"]["source"] == "kabo"
    assert items[0]["reels_using"]["type"] == "estimate" and items[10]["reels_using"]["type"] == "unavailable"
    assert items[0]["rank_movement"]["type"] == "unavailable"  # one observation only
    assert r["meta"]["coverage"]["state"] == "partial" and r["meta"]["coverage"]["sources"] == ["kabo"]
    assert_labelled(r)
    d = c.get(f"/api/v2/instagram/audio/{TOP}").json()
    assert d["data"]["item"]["id"] == TOP and len(d["data"]["series"]["rank"]) == 1 and d["data"]["series"]["reels_using"]
    assert c.get("/api/v2/instagram/audio/nope").status_code == 404
    assert c.get("/api/v2/instagram/audio?q=zzzzzz").json()["data"]["items"] == []
    assert c.get("/api/v2/instagram/audio?range=1y").status_code == 422


def test_audio_rank_movement_needs_two_observations(db):
    save_result(db, CollectionResult(signals=kabo(NOW - timedelta(days=1))))
    save_result(db, CollectionResult(signals=kabo(NOW)))
    sync_audio(db)
    top = client().get("/api/v2/instagram/audio").json()["data"]["items"][0]
    assert top["rank_movement"]["type"] == "derived" and top["rank_movement"]["value"] == 0


def test_hashtags_growth_unavailable_then_derived(db):
    c = client()
    ig_week(db, NOW - timedelta(days=7), {"fitness": 577_000_000.0, "newtag": 1_000_000.0})
    r = c.get("/api/v2/instagram/hashtags?range=30d").json()
    assert r["meta"]["coverage"]["state"] == "partial" and r["data"]["items"][0]["weekly_growth"]["type"] == "unavailable"
    ig_week(db, NOW, {"fitness": 577_900_000.0, "newtag": 1_500_000.0})
    r = c.get("/api/v2/instagram/hashtags?range=30d&sort=growth").json()
    it = r["data"]["items"]
    assert it[0]["hashtag"] == "#newtag" and it[0]["weekly_growth"]["type"] == "derived" and it[0]["weekly_growth"]["value"] == 50.0
    assert it[0]["total"]["type"] == "estimate" and it[0]["total"]["rounded"] is True and it[0]["category_rank"]["type"] == "measured"
    assert it[0]["sampled_posts_per_hour"]["type"] == "unavailable" and r["meta"]["coverage"]["state"] == "live"
    assert_labelled(r)
    em = c.get("/api/v2/instagram/hashtags?sort=emerging").json()["data"]["items"]
    assert [x["hashtag"] for x in em] == ["#newtag", "#fitness"] and all(x["weekly_growth"]["reliable"] for x in em)
    assert c.get("/api/v2/instagram/hashtags?category=finance").json()["data"]["items"] == []
    assert c.get("/api/v2/instagram/hashtags?category=bogus").status_code == 422
    d = c.get("/api/v2/instagram/hashtags/newtag").json()
    assert len(d["data"]["series"]["total"]) == 2 and d["data"]["sample"]["type"] == "unavailable"
    assert c.get("/api/v2/instagram/hashtags/missing").status_code == 404


def test_snapshots_and_status(db):
    save_result(db, CollectionResult(signals=kabo(NOW)))
    sync_audio(db)
    ig_week(db, NOW, {"fitness": 577_900_000.0})
    c = client()
    day = NOW.date().isoformat()
    assert c.get("/api/v2/instagram/snapshots/dates?section=audio").json()["data"]["dates"] == [day]
    s = c.get(f"/api/v2/instagram/snapshots?section=audio&date={day}").json()
    assert len(s["data"]["items"]) == 20 and s["data"]["items"][0]["rank"]["value"] == 1
    assert c.get(f"/api/v2/instagram/snapshots?section=hashtags&date={day}").json()["data"]["items"][0]["total"]["type"] == "estimate"
    assert c.get("/api/v2/instagram/snapshots?section=audio&date=2020-01-01").json()["meta"]["coverage"]["state"] == "empty"
    assert c.get("/api/v2/instagram/snapshots?section=audio&date=bad").status_code == 422
    assert c.get("/api/v2/instagram/snapshots?section=reels&date=" + day).status_code == 422
    st = c.get("/api/v2/instagram/status").json()["data"]
    assert {p["provider"] for p in st["providers"]} >= {"instagram_audio_kabo", "instagram_hashtag_ignix"} and "views" in st["unavailable"]
