import asyncio

import httpx
import pytest

from app.providers.http import HttpClient, HttpError


def run(c):
    return asyncio.run(c)


async def _no_sleep(_):
    return None


def test_sends_identified_user_agent():
    seen = {}

    def handler(req):
        seen["ua"] = req.headers["user-agent"]
        return httpx.Response(200, json={"ok": True})

    c = HttpClient(transport=httpx.MockTransport(handler), sleep=_no_sleep)
    assert run(c.get_json("https://a.test/x")) == {"ok": True}
    assert "trending.izdrail.com" in seen["ua"]


def test_retries_then_succeeds():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(503) if calls["n"] < 3 else httpx.Response(200, text="fine")

    c = HttpClient(transport=httpx.MockTransport(handler), sleep=_no_sleep, retries=2)
    assert run(c.get_text("https://a.test/x")) == "fine" and calls["n"] == 3


def test_gives_up_with_status():
    c = HttpClient(transport=httpx.MockTransport(lambda r: httpx.Response(429)), sleep=_no_sleep, retries=1)
    with pytest.raises(HttpError) as e:
        run(c.get("https://a.test/x"))
    assert e.value.status_code in (None, 429)


def test_client_error_not_retried():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(404)

    c = HttpClient(transport=httpx.MockTransport(handler), sleep=_no_sleep, retries=3)
    with pytest.raises(HttpError):
        run(c.get("https://a.test/x"))
    assert calls["n"] == 1


def test_per_host_spacing_sleeps():
    slept = []

    async def sl(s):
        slept.append(s)

    c = HttpClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text="")), sleep=sl,
                   min_interval_by_host={"a.test": 5.0})

    async def go():
        await c.get("https://a.test/1")
        await c.get("https://a.test/2")

    run(go())
    assert slept and slept[0] > 0
