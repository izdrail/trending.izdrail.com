import asyncio
from datetime import datetime, timedelta

import httpx
from fastapi.testclient import TestClient

from app.ai import instagram as ai_ig
from app.ai.client import OllamaClient
from app.factory import create_app
from app.providers.registry import discover
from ai_helpers import llm_transport
from test_instagram_api import NOW, ig_week, kabo, assert_labelled, TOP
from app.db.repository import save_result
from app.providers.dto import CollectionResult
from app.services.instagram_audio import sync_audio

discover()


def run(c):
    return asyncio.run(c)


def llm(reply, calls=None):
    return OllamaClient(base_url="http://ai.test", model="m", transport=llm_transport(reply, calls), cache_ttl=0)


def two_audio_days(db):
    save_result(db, CollectionResult(signals=kabo(NOW - timedelta(days=1))))
    save_result(db, CollectionResult(signals=kabo(NOW)))
    sync_audio(db)


def two_hashtag_weeks(db):
    ig_week(db, NOW - timedelta(days=7), {"fitness": 577_000_000.0, "newtag": 1_000_000.0})
    ig_week(db, NOW, {"fitness": 577_900_000.0, "newtag": 1_500_000.0})


def test_refuses_without_calling_model_when_under_guards(db):
    calls = []
    save_result(db, CollectionResult(signals=kabo(NOW)))
    sync_audio(db)  # one observation only
    out = run(ai_ig.explain(db, "audio", TOP, client=llm("x", calls)))
    assert out["state"] == "insufficient_data" and out["text"] is None and calls == [] and "two rank observations" in out["reason"]
    ig_week(db, NOW, {"newtag": 1_000_000.0})
    out = run(ai_ig.explain(db, "hashtags", "newtag", client=llm("x", calls)))
    assert out["state"] == "insufficient_data" and calls == []
    assert run(ai_ig.explain(db, "topics", "anything", client=llm("x", calls)))["state"] == "insufficient_data" and calls == []
    assert run(ai_ig.explain(db, "hashtags", "nope", client=llm("x", calls)))["state"] == "insufficient_data" and calls == []


def test_hashtag_explanation_grounded_labelled_and_cached(db):
    two_hashtag_weeks(db)
    calls = []
    text = "#newtag grew 50% week on week, from about 1,000,000 to about 1,500,000 posts. The totals are estimates from ignix and the growth is derived. The cause is not in the data."
    out = run(ai_ig.explain(db, "hashtags", "newtag", client=llm(text, calls)))
    assert out["state"] == "ok" and out["ai_generated"] is True and out["llm_status"] == "ok" and out["id"]
    assert {g["type"] for g in out["grounded_on"]} == {"estimate", "derived", "measured"}
    assert all(g["source"] == "ignix" for g in out["grounded_on"])
    assert "not in the data" in calls[0]["messages"][-1]["content"] or "cannot say why" in calls[0]["messages"][-1]["content"]
    again = run(ai_ig.explain(db, "hashtags", "newtag", client=llm("other", calls)))
    assert again["cached"] is True and again["text"] == out["text"] and len(calls) == 1


def test_invented_number_is_rejected_and_falls_back_to_stored_metrics(db):
    two_hashtag_weeks(db)
    out = run(ai_ig.explain(db, "hashtags", "newtag", client=llm("#newtag exploded by 900% because of a viral challenge.")))
    assert out["ai_generated"] is False and out["llm_status"].startswith("rejected") and "900" not in out["text"]
    assert out["text"].startswith("Computed from stored metrics") and "weekly growth is 50%" in out["text"]
    assert db.query(ai_ig.AIInsight).filter(ai_ig.AIInsight.kind == ai_ig.KIND).count() == 0  # fallbacks are not cached as AI text


def test_model_down_falls_back_without_error(db):
    two_hashtag_weeks(db)
    down = OllamaClient(base_url="http://ai.test", model="m", transport=httpx.MockTransport(lambda r: httpx.Response(502)), cache_ttl=0)
    out = run(ai_ig.explain(db, "hashtags", "newtag", client=down))
    assert out["state"] == "ok" and out["ai_generated"] is False and out["llm_status"].startswith("unavailable") and out["text"]


def test_audio_explanation_keeps_estimate_label(db):
    two_audio_days(db)
    ev, grounded, reason = ai_ig.audio_evidence(db, TOP, "30d")
    assert reason is None
    types = {g["metric"]: g["type"] for g in grounded}
    assert types["audio_rank"] == "measured" and types["rank_movement"] == "derived" and types["audio_reels_using"] == "estimate"
    assert all(g["source"] == "kabo" for g in grounded)


def test_api_routes(db, monkeypatch):
    two_hashtag_weeks(db)
    import app.ai.generate as gen
    monkeypatch.setattr(gen, "get_client", lambda: llm("#newtag grew 50% as derived from ignix estimates. The cause is not in the data."))
    c = TestClient(create_app(start_scheduler=False))
    r = c.post("/api/v2/instagram/explanations", json={"section": "hashtags", "key": "newtag"}).json()
    assert r["data"]["state"] == "ok" and r["data"]["ai_generated"] is True
    eid = r["data"]["id"]
    g = c.get(f"/api/v2/instagram/explanations/{eid}").json()
    assert g["data"]["text"] == r["data"]["text"] and g["data"]["cached"] is True
    assert c.get("/api/v2/instagram/explanations/999999").status_code == 404
    assert c.post("/api/v2/instagram/explanations", json={"section": "bogus", "key": "x"}).status_code == 422
    assert c.post("/api/v2/instagram/explanations", json={"section": "topics", "key": "x"}).json()["data"]["state"] == "insufficient_data"
