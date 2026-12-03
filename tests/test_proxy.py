import asyncio

import httpx

from app.providers.base import CollectContext
from app.providers.http import HttpClient
from app.providers.proxy import proxy_for
from app.providers.registry import discover, get_provider

discover()


def test_proxy_resolution_only_for_the_two_providers():
    env = {"TRENDING_SCRAPE_PROXY": "http://shared:3128", "REDDIT_PROXY": "http://r:1"}
    assert proxy_for("reddit", env) == "http://r:1"
    assert proxy_for("google_trends_interest", env) == "http://shared:3128"
    assert proxy_for("hackernews", env) is None and proxy_for("google_trends", env) is None
    assert proxy_for("reddit", {}) is None and proxy_for("reddit", {"REDDIT_PROXY": " "}) is None


def test_http_client_accepts_proxy_and_defaults_to_direct():
    c = HttpClient(proxy="http://127.0.0.1:3128")
    assert c._client is not None
    asyncio.run(c.aclose())
    asyncio.run(HttpClient().aclose())


def test_reddit_uses_proxied_client_only_when_configured(monkeypatch):
    import app.providers.impl.reddit as rd
    made = []

    class Fake(HttpClient):
        def __init__(self, **kw):
            made.append(kw.get("proxy"))
            super().__init__(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"data": {"children": []}})),
                             sleep=lambda s: asyncio.sleep(0))

    monkeypatch.setattr(rd, "HttpClient", Fake)
    direct = HttpClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"data": {"children": []}})))
    p = get_provider("reddit")
    monkeypatch.setattr(p, "SPACING_S", 0)
    asyncio.run(p.collect(CollectContext(http=direct, env={})))
    assert made == []  # unset: the shared client, exactly as before
    asyncio.run(p.collect(CollectContext(http=direct, env={"TRENDING_SCRAPE_PROXY": "http://p:3128"})))
    assert made == ["http://p:3128"]


def test_google_interest_passes_proxy_to_client_factory():
    p = get_provider("google_trends_interest")
    seen = []

    class Fake:
        def interest_over_time(self, *a, **k):
            import pandas as pd
            return pd.DataFrame()

        def related_queries(self, *a, **k):
            return {}

    old = p.client_factory
    p.client_factory = lambda proxy=None: (seen.append(proxy), Fake())[1]
    try:
        ctx = CollectContext(http=None, keywords=["x"], env={"GOOGLE_TRENDS_INTEREST_PROXY": "http://g:1"})
        asyncio.run(p.collect(ctx))
        asyncio.run(p.collect(CollectContext(http=None, keywords=["x"], env={})))
    finally:
        p.client_factory = old
    assert seen == ["http://g:1", None]
