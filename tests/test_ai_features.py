import asyncio

from fastapi.testclient import TestClient

from app.ai import analysis, chat, content
from app.ai.client import OllamaClient
from ai_helpers import llm_transport, seed


def run(c):
    return asyncio.run(c)


def client_for(reply, calls=None):
    return OllamaClient(base_url="http://ai.test", model="m", transport=llm_transport(reply, calls), cache_ttl=0)


def test_analyze_unknown_keyword_refuses_without_calling_model(db):
    calls = []
    out = run(analysis.analyze(db, "zzz unknown", client=client_for("x", calls)))
    assert out["has_data"] is False and calls == [] and out["sources"] == []


def test_analyze_grounded(db):
    t = seed(db)
    reply = lambda body: "Pageviews peaked at a latest value of 60 [S1] and a release headline exists [A1]."
    out = run(analysis.analyze(db, "rust lang", client=client_for(reply), refresh=True))
    assert out["has_data"] and out["llm_status"] == "ok"
    assert "60" in out["why_trending"] and "[" not in out["why_trending"]
    assert out["sources"] and "not predictions" in out["opportunities_note"]


def test_analyze_rejects_invented_numbers_and_falls_back(db):
    seed(db)
    out = run(analysis.analyze(db, "rust lang", client=client_for("It grew 900% last week."), refresh=True))
    assert out["llm_status"].startswith("rejected")
    assert "900" not in out["why_trending"] and "latest 60" in out["why_trending"]


def test_analyze_model_down_still_returns_stats(db):
    seed(db)
    import httpx
    c = OllamaClient(base_url="http://ai.test", model="m", transport=httpx.MockTransport(lambda r: httpx.Response(502)))
    out = run(analysis.analyze(db, "rust lang", client=c, refresh=True))
    assert out["llm_status"].startswith("unavailable") and out["stats"]


def test_content_items_need_valid_citations(db):
    seed(db)
    good = '{"items":[{"text":"Is rust lang worth learning in 2026?","based_on":["Q1"]},{"text":"No source idea","based_on":[]},{"text":"Grew 500%","based_on":["S1"]}]}'
    # tags depend on row ids; use ids from DB
    from app.ai.grounding import build_evidence, find_topic
    ev = build_evidence(db, find_topic(db, "rust lang"))
    qtag = next(f.tag for f in ev.facts if f.type == "question")
    good = good.replace("Q1", qtag).replace("S1", ev.facts[0].tag).replace("2026", "8")
    out = run(content.generate(db, "rust lang", "headlines", client_for(good)))
    assert [i["text"] for i in out["items"]] == ["Is rust lang worth learning in 8?"]


def test_long_tail_and_gaps_are_deterministic(db):
    seed(db)
    lt = run(content.generate(db, "rust lang", "long_tail"))
    gaps = run(content.generate(db, "rust lang", "content_gaps"))
    assert lt["items"][0]["text"] == "is rust lang worth learning" and gaps["items"]


def test_chat_refuses_without_data_and_cites_with_data(db):
    calls = []
    r = run(chat.answer(db, "tell me about quantum bananas", client=client_for("x", calls)))
    assert r["has_data"] is False and calls == []
    seed(db)
    r = run(chat.answer(db, "how is rust lang doing?", client=client_for("Latest pageviews value is 60.")))
    assert r["has_data"] and r["sources"] and "60" in r["answer"]


def test_endpoints(db):
    from app.factory import create_app
    seed(db)
    c = TestClient(create_app(start_scheduler=False))
    r = c.post("/api/v2/ai/content", json={"keyword": "rust lang", "kind": "long_tail"})
    assert r.status_code == 200 and r.json()["data"]["items"]
    assert c.post("/api/v2/ai/content", json={"keyword": "rust lang", "kind": "bogus"}).status_code == 422
    r = c.post("/api/v2/ai/analyze", json={"keyword": "nope nope"})
    assert r.json()["data"]["has_data"] is False
    d = c.get("/api/v2/ai/discovery").json()
    assert d["data"]["items"] and d["meta"]["generated_at"]
