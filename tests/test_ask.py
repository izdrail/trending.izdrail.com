import asyncio
from datetime import datetime, timedelta

from fastapi.testclient import TestClient

from app.ai import ask
from app.ai.client import AIUnavailable
from app.db.repository import save_result
from app.factory import create_app
from app.providers.dto import CollectionResult, MetricType, Signal
from app.services.rollup import rollup_recent


def test_parse_category_window_kind():
    q = ask.parse("What is trending in gaming today?")
    assert (q["category"], q["range"], q["kind"]) == ("gaming", "24h", "trending")
    q = ask.parse("which AI topics are falling this month")
    assert (q["category"], q["range"], q["kind"]) == ("ai", "30d", "declining")
    assert ask.parse("what is rising")["range"] == "7d"


class Down:
    model = "x"

    async def chat(self, *a, **k):
        raise AIUnavailable("down")


def seed(db):
    now = datetime.utcnow()
    sigs = [Signal(provider="hackernews", keyword="Zig 1.0 released", metric_name="score", metric_type=MetricType.MEASURED,
                   value=100 + d * 40, captured_at=now - timedelta(days=d), category="gaming") for d in range(6)]
    save_result(db, CollectionResult(signals=sigs))
    rollup_recent(db, now)


def test_ask_empty_refuses_without_calling_model(db):
    class Boom:
        async def chat(self, *a, **k):
            raise AssertionError("model must not be called with no rows")

    r = asyncio.run(ask.ask(db, "what is trending in gaming today", Boom()))
    assert r["has_data"] is False and r["items"] == [] and r["llm_status"] == "not_called"


def test_ask_deterministic_fallback_when_ai_down_uses_only_rows(db):
    seed(db)
    r = asyncio.run(ask.ask(db, "what is trending in gaming this week", Down()))
    assert r["has_data"] and r["llm_status"].startswith("unavailable")
    assert "Zig 1.0 released" in r["answer"] and r["answer"] == r["deterministic_answer"]
    assert any(i["title"] == "Zig 1.0 released" and i["type"] == "social" for i in r["items"])
    assert r["interpreted"] == {"category": "gaming", "range": "7d", "kind": "trending"}


def test_ask_rejects_invented_numbers(db):
    seed(db)

    class Liar:
        model = "x"

        async def chat(self, *a, **k):
            return "Zig is up 98765% [T1]"

    r = asyncio.run(ask.ask(db, "what is trending in gaming this week", Liar()))
    assert "98765" not in r["answer"] and r["llm_status"].startswith("rejected")


def test_ask_endpoint_validates():
    c = TestClient(create_app())
    assert c.post("/api/v2/ai/ask", json={"message": ""}).status_code == 422
    assert c.post("/api/v2/ai/ask", json={"message": "x" * 501}).status_code == 422


def test_ask_falls_back_when_model_leaks_reasoning(db):
    seed(db)

    class Thinker:
        model = "x"

        async def chat(self, *a, **k):
            return "We are given a list of evidence. We need to answer about Zig [T1]."

    r = asyncio.run(ask.ask(db, "what is trending in gaming this week", Thinker()))
    assert "We are given" not in r["answer"] and r["answer"] == r["deterministic_answer"]
    assert r["llm_status"].startswith("rejected")


def test_ask_uses_configurable_non_thinking_model(db, monkeypatch):
    seed(db)
    monkeypatch.setenv("AI_ASK_MODEL", "gemma3:4b")
    seen = {}

    class Ok:
        model = "qwen3:4b"

        async def chat(self, *a, **k):
            seen.update(k)
            return "Zig 1.0 released leads gaming [S1]."

    r = asyncio.run(ask.ask(db, "what is trending in gaming this week", Ok()))
    assert seen["model"] == "gemma3:4b"
    assert r["llm_status"] == "ok" or r["llm_status"].startswith("rejected")


def test_gibberish_is_refused_without_model_or_rows(db):
    seed(db)

    class Boom:
        async def chat(self, *a, **k):
            raise AssertionError("model must not be called for unintelligible input")

    r = asyncio.run(ask.ask(db, "asdkjh qwpoei zxmnc", Boom()))
    assert r["has_data"] is False and r["items"] == [] and r["llm_status"] == "not_called"
    assert "couldn't tell" in r["answer"]
    assert ask.parse("what is trending")["understood"] and ask.parse("gaming")["understood"]


def test_reasoning_openers_detected():
    from app.ai.generate import looks_like_reasoning
    for t in ("First, the user's question is about X.", "Okay, let me see", "The user's query asks...", "So, the user wants"):
        assert looks_like_reasoning(t)
    assert not looks_like_reasoning("Zig leads gaming this week.")


def test_subject_extraction_and_topic_retrieval(db):
    from app.db.models import ArticleRow
    seed(db)
    assert ask.extract_subject(db, "what is trending in gaming this week") is None
    assert ask.extract_subject(db, "fastest rising topics this month") is None
    assert ask.extract_subject(db, "news about bitcoin") == "bitcoin"
    assert ask.extract_subject(db, "tell me about Taylor Swift?") == "Taylor Swift"
    assert ask.extract_subject(db, "tell me about Zig 1.0 released") == "Zig 1.0 released"  # known topic


def test_topic_question_is_answered_from_topic_rows_not_global_trending(db):
    seed(db)

    class Down2:
        model = "x"

        async def chat(self, *a, **k):
            raise AIUnavailable("down")

    r = asyncio.run(ask.ask(db, "tell me about Zig 1.0 released", Down2()))
    assert r["has_data"] and r["interpreted"]["subject"] == "Zig 1.0 released"
    assert "Zig 1.0 released" in r["deterministic_answer"]
    r2 = asyncio.run(ask.ask(db, "tell me about Taylor Swift", Down2()))
    assert r2["has_data"] is False and r2["items"] == []   # honest no-data, not global trending


def test_category_match_is_whole_word(db):
    assert ask.parse("tell me about Michael Caine")["category"] is None
    assert ask.parse("what is trending in ai")["category"] == "ai"


def test_tag_in_subject_position_falls_back_to_deterministic(db):
    seed(db)

    class Frag:
        model = "x"

        async def chat(self, *a, **k):
            return "There are several trending topics, and S1. [T1] highlight Zig."

    r = asyncio.run(ask.ask(db, "what is trending in gaming this week", Frag()))
    assert r["answer"] == r["deterministic_answer"] and r["llm_status"].startswith("rejected")


def test_ask_prompt_asks_for_titles_not_tags(db):
    seed(db)
    seen = {}

    class Spy:
        model = "x"

        async def chat(self, system, user, **k):
            seen["system"], seen["user"] = system, user
            return "Zig 1.0 released is the top gaming item this week."

    r = asyncio.run(ask.ask(db, "what is trending in gaming this week", Spy()))
    assert "Do NOT write evidence tags" in seen["system"] and "raw platform counts" in seen["system"] and "never by tag" in seen["user"]
    assert r["llm_status"] == "ok" and r["answer"].startswith("Zig 1.0 released")


def test_rising_question_on_young_dataset_falls_back_honestly(db):
    import asyncio
    from datetime import datetime
    from app.ai import ask as ask_mod
    from app.db.repository import save_result
    from app.providers.dto import CollectionResult, MetricType, Signal
    from app.services.rollup import rollup_recent
    now = datetime.utcnow()
    save_result(db, CollectionResult(signals=[Signal(provider="hackernews", keyword="New console launch", metric_name="points",
                                                     metric_type=MetricType.MEASURED, value=300, captured_at=now)]))
    rollup_recent(db, now)
    r = asyncio.run(ask_mod.ask(db, "What is rising this week?", client=None, now=now))
    assert r["has_data"] and r["note"] and "enough history" in r["answer"] and "New console launch" in r["answer"]
    assert r["llm_status"] == "not_called" and r["interpreted"]["kind"] == "rising"


def test_category_word_not_mistaken_for_hashtag_subject(db):
    """'what is trending in technology today?' must not extract the '#technology' hashtag topic as the subject."""
    from app.db.models import Topic
    db.add(Topic(slug="technology", name="#technology", category="uncategorised"))
    db.commit()
    from app.ai import ask as ask_mod
    assert ask_mod.extract_subject(db, "what is trending in technology today?") is None
