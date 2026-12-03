import asyncio

import httpx
import pytest

from app.ai.client import AIUnavailable, OllamaClient


def run(c):
    return asyncio.run(c)


def make(handler, **kw):
    return OllamaClient(base_url="http://ai.test", model="m", transport=httpx.MockTransport(handler), **kw)


def test_chat_posts_to_ollama_and_caches():
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(200, json={"message": {"content": " hello "}})

    c = make(handler)
    assert run(c.chat("sys", "hi")) == "hello"
    assert run(c.chat("sys", "hi")) == "hello"
    assert len(calls) == 1
    assert calls[0].url.path == "/api/chat"
    assert b'"stream":false' in calls[0].content.replace(b" ", b"")


def test_http_error_and_timeout_become_unavailable():
    c = make(lambda r: httpx.Response(502))
    with pytest.raises(AIUnavailable):
        run(c.chat("s", "u"))

    def boom(req):
        raise httpx.ConnectTimeout("x")

    with pytest.raises(AIUnavailable):
        run(make(boom).chat("s", "u"))


def test_json_mode():
    c = make(lambda r: httpx.Response(200, json={"message": {"content": '{"a": 1}'}}))
    assert run(c.chat_json("s", "u")) == {"a": 1}
    bad = make(lambda r: httpx.Response(200, json={"message": {"content": "nope"}}))
    with pytest.raises(AIUnavailable):
        run(bad.chat_json("s", "u"))


def test_disabled(monkeypatch):
    monkeypatch.setenv("AI_ENABLED", "false")
    with pytest.raises(AIUnavailable):
        run(make(lambda r: httpx.Response(200)).chat("s", "u"))


def test_think_blocks_are_stripped():
    from app.ai.client import strip_thinking
    assert strip_thinking("<think>we are given</think>\nFinal answer") == "Final answer"
    assert strip_thinking("<think>never closed reasoning") == ""
    c = make(lambda r: httpx.Response(200, json={"message": {"content": "<think>x</think>ok"}}))
    assert run(c.chat("s", "u")) == "ok"
