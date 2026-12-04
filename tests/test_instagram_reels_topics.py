from datetime import datetime, timedelta

from fastapi.testclient import TestClient

from app.db.models import IgHashtag, IgMediaObs, IgTerm
from app.factory import create_app
from test_instagram_api import assert_labelled

NOW = datetime.utcnow().replace(minute=0, second=0, microsecond=0)


def client():
    return TestClient(create_app(start_scheduler=False))


def tag(db, name="fitness"):
    h = IgHashtag(name=name, ig_hashtag_id="1", status="watchlist")
    db.add(h)
    db.flush()
    return h


def media(db, h, at, mid, typ, likes, com):
    db.add(IgMediaObs(ig_media_id=mid, hashtag_id=h.id, media_type=typ, like_count=likes, comments_count=com, posted_at=at, observed_at=at))


def test_empty_is_needs_credentials(db):
    for p in ("reels", "topics"):
        r = client().get(f"/api/v2/instagram/{p}").json()
        assert r["data"]["items"] == [] and r["meta"]["coverage"]["state"] == "needs_credentials"
    assert client().get("/api/v2/instagram/reels").json()["data"]["unavailable"]["views"]["type"] == "unavailable"


def test_reel_engagement_video_only_hidden_likes_and_velocity(db):
    h = tag(db)
    t0, t1 = NOW - timedelta(hours=4), NOW - timedelta(hours=2)
    for at, k in ((t0, 0), (t1, 1)):
        media(db, h, at, "a", "VIDEO", 100 + 40 * k, 10)
        media(db, h, at, "b", "VIDEO", None, 4)      # hidden likes
        media(db, h, at, "c", "IMAGE", 9999, 999)    # not a Reel: must not move reel means
    db.commit()
    r = client().get("/api/v2/instagram/reels").json()
    it = r["data"]["items"][0]
    assert it["hashtag"] == "#fitness" and it["sample_size"]["value"] == 3 and it["reel_count"]["value"] == 2
    assert it["likes_mean"]["value"] == 140 and it["likes_mean"]["n"] == 1 and it["likes_mean"]["type"] == "derived"  # hidden-likes Reel excluded, image excluded
    assert it["engagement_mean"]["value"] == 150 and it["like_velocity"]["value"] == 20.0 and it["like_velocity"]["n"] == 1
    assert it["views"]["type"] == "unavailable" and it["engagement_rate"]["type"] == "unavailable"
    assert "permalink" not in str(r) and "media_id" not in str(r) and set(it) >= {"hashtag", "sample_size"}  # aggregates only, no post rows
    assert_labelled(r)
    assert r["meta"]["coverage"]["state"] == "partial"
    assert client().get("/api/v2/instagram/reels?hashtag=nope").json()["data"]["items"] == []


def test_velocity_unavailable_with_one_poll(db):
    h = tag(db)
    media(db, h, NOW - timedelta(hours=1), "a", "VIDEO", 10, 1)
    db.commit()
    it = client().get("/api/v2/instagram/reels").json()["data"]["items"][0]
    assert it["like_velocity"]["type"] == "unavailable"


def term(db, h, at, t, c, kind="keyword"):
    db.add(IgTerm(term=t, kind=kind, hashtag_id=h.id, observed_at=at, count=c))


def test_topics_need_four_days_then_rank_rising_terms(db):
    h = tag(db)
    for d in range(2):
        term(db, h, NOW - timedelta(days=d), "kettlebell", 5)
    db.commit()
    r = client().get("/api/v2/instagram/topics?range=30d").json()
    assert r["data"]["items"] == [] and r["meta"]["coverage"]["state"] == "partial" and "4 days" in r["meta"]["coverage"]["note"]
    db.query(IgTerm).delete()
    series = {"rising": [0, 1, 6, 9], "steady": [8, 9, 8, 9], "falling": [9, 8, 6, 5], "tiny": [0, 0, 1, 1]}
    for name, vals in series.items():
        for i, v in enumerate(vals):
            term(db, h, NOW - timedelta(days=3 - i), name, v)
    term(db, h, NOW, "rising", 0, kind="hashtag")  # unrelated row of the other kind
    db.commit()
    r = client().get("/api/v2/instagram/topics?range=30d").json()
    items = r["data"]["items"]
    assert [x["term"] for x in items] == ["rising"] and items[0]["score"]["type"] == "derived" and items[0]["score"]["n"] == 4
    assert items[0]["related_hashtags"] == ["#fitness"] and r["meta"]["coverage"]["state"] == "live"
    assert_labelled(r)
    vol = client().get("/api/v2/instagram/topics?range=30d&sort=volume&kind=keyword").json()["data"]["items"]
    assert vol[0]["term"] in ("rising", "steady") and {x["term"] for x in vol} == set(series)
    assert vol[1]["score"]["type"] in ("unavailable", "derived")
    assert client().get("/api/v2/instagram/topics?kind=bogus").status_code == 422


def test_kind_filter_with_only_other_kind_is_not_needs_credentials(db):
    h = tag(db)
    term(db, h, NOW, "kettlebell", 3)
    db.commit()
    r = client().get("/api/v2/instagram/topics?kind=hashtag").json()
    assert r["data"]["items"] == [] and r["meta"]["coverage"]["state"] == "partial" and "hashtag" in r["meta"]["coverage"]["note"]
