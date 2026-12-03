import asyncio
import base64
from datetime import datetime

import httpx
import pytest

from app.providers.base import CollectContext
from app.providers.dto import MetricType
from app.providers.http import HttpClient
from app.services.news_utils import (cluster_titles, decode_google_news_url, parse_news_rss, parse_traffic,
                                     parse_trends_rss, split_title_publisher)

TRENDS_RSS = """<?xml version="1.0"?><rss xmlns:ht="https://trends.google.com/trending/rss" version="2.0"><channel>
<item><title>arsenal</title><ht:approx_traffic>200K+</ht:approx_traffic><link>https://trends.google.com/trending?geo=GB</link>
<pubDate>Wed, 02 Dec 2026 22:00:00 -0800</pubDate>
<ht:news_item><ht:news_item_title>Arsenal win again</ht:news_item_title><ht:news_item_snippet>Short snippet</ht:news_item_snippet>
<ht:news_item_url>https://bbc.example/a1</ht:news_item_url><ht:news_item_source>BBC</ht:news_item_source></ht:news_item></item>
<item><title>weather</title><ht:approx_traffic>500+</ht:approx_traffic><link>https://trends.google.com/x</link></item>
</channel></rss>"""

tok = base64.urlsafe_b64encode(b'\x08\x13"\x0aabc' + b"https://pub.example/story-1" + b"\xd2\x01\x00").decode().rstrip("=")
NEWS_RSS = f"""<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>Big storm hits UK coast - The Guardian</title><link>https://news.google.com/rss/articles/{tok}?oc=5</link>
<pubDate>Thu, 03 Dec 2026 10:00:00 GMT</pubDate>
<description>&lt;ol&gt;&lt;li&gt;&lt;a href="https://news.google.com/rss/articles/zzz"&gt;Big storm hits UK coast&lt;/a&gt;&amp;nbsp;&lt;font color="#6f6f6f"&gt;The Guardian&lt;/font&gt;&lt;/li&gt;
&lt;li&gt;&lt;a href="https://news.google.com/rss/articles/yyy"&gt;Storm hits UK coast hard&lt;/a&gt;&amp;nbsp;&lt;font color="#6f6f6f"&gt;Sky News&lt;/font&gt;&lt;/li&gt;&lt;/ol&gt;</description>
<source url="https://theguardian.com">The Guardian</source></item>
<item><title>Markets rally - Reuters</title><link>https://news.google.com/rss/articles/opaque123</link>
<pubDate>Thu, 03 Dec 2026 09:00:00 GMT</pubDate><source url="https://reuters.com">Reuters</source></item>
</channel></rss>"""


def run(c):
    return asyncio.run(c)


async def _nosleep(_):
    return None


def ctx_for(handler, **kw):
    http = HttpClient(transport=httpx.MockTransport(handler), sleep=_nosleep, retries=0)
    return CollectContext(http=http, **kw)


def test_parse_traffic_buckets():
    assert parse_traffic("200K+") == 200000 and parse_traffic("2M+") == 2e6 and parse_traffic("500+") == 500
    assert parse_traffic(None) is None and parse_traffic("abc") is None


def test_parse_trends_rss():
    items = parse_trends_rss(TRENDS_RSS)
    assert [i["keyword"] for i in items] == ["arsenal", "weather"]
    assert items[0]["traffic"] == 200000 and items[0]["news"][0]["source"] == "BBC"


def test_decode_google_news_url():
    assert decode_google_news_url(f"https://news.google.com/rss/articles/{tok}?oc=5") == "https://pub.example/story-1"
    assert decode_google_news_url("https://news.google.com/rss/articles/opaque123") == "https://news.google.com/rss/articles/opaque123"
    assert decode_google_news_url("https://example.com/a") == "https://example.com/a"


def test_title_publisher_split():
    assert split_title_publisher("Storm - The Guardian", "The Guardian") == ("Storm", "The Guardian")
    assert split_title_publisher("Storm - Sky", None) == ("Storm", "Sky")
    assert split_title_publisher("No publisher here", None) == ("No publisher here", None)


def test_parse_news_rss_related_and_attribution():
    items = parse_news_rss(NEWS_RSS)
    assert items[0]["title"] == "Big storm hits UK coast" and items[0]["source"] == "The Guardian"
    assert {r["source"] for r in items[0]["related"]} == {"Sky News"}
    assert items[0]["published_at"] == datetime(2026, 12, 3, 10, 0)


def test_cluster_titles():
    idx = cluster_titles(["Big storm hits UK coast", "Storm hits UK coast hard", "Markets rally on rate cut"])
    assert idx[0] == idx[1] != idx[2]


def test_google_trends_provider_emits_labelled_signals_and_survives_one_bad_geo():
    from app.providers.impl.google_trends import GoogleTrendsProvider

    def h(req):
        return httpx.Response(200, text=TRENDS_RSS) if req.url.params["geo"] == "GB" else httpx.Response(500)

    res = run(GoogleTrendsProvider().collect(ctx_for(h, geos=["US", "GB"])))
    vol = [s for s in res.signals if s.metric_name == "search_volume_bucket"]
    assert {s.geo for s in res.signals} == {"GB"}
    assert all(s.metric_type == MetricType.ESTIMATE for s in vol) and vol[0].value == 200000
    assert res.articles[0].source == "BBC" and res.articles[0].keyword == "arsenal"


def test_google_trends_provider_raises_when_all_geos_fail():
    from app.providers.impl.google_trends import GoogleTrendsProvider
    with pytest.raises(RuntimeError):
        run(GoogleTrendsProvider().collect(ctx_for(lambda r: httpx.Response(500), geos=["US"])))


def test_interest_provider_with_fake_client_and_quota_error():
    import pandas as pd
    from app.providers.impl.google_trends import GoogleTrendsInterestProvider

    class Fake:
        def interest_over_time(self, kws, geo="", timeframe=""):
            return pd.DataFrame({kws[0]: [10, 55]}, index=pd.to_datetime(["2026-12-01", "2026-12-02"]))

        def related_queries(self, kw, geo="", timeframe=""):
            return {"rising": pd.DataFrame({"query": ["ai news", "foo"], "value": ["Breakout", 150]}), "top": None}

    p = GoogleTrendsInterestProvider()
    p.client_factory = lambda: Fake()
    res = run(p.collect(CollectContext(http=None, geos=["GB"], keywords=["ai"])))
    assert {s.metric_type for s in res.signals} == {MetricType.INDEX}
    assert [s.value for s in res.signals if s.metric_name == "interest"] == [10.0, 55.0]
    rising = {s.keyword: s.value for s in res.signals if s.metric_name == "related_rising_growth_pct"}
    assert rising == {"ai news": 5000.0, "foo": 150.0}
    assert run(p.collect(CollectContext(http=None, keywords=[]))).item_count == 0

    class Quota:
        def interest_over_time(self, *a, **k):
            raise Exception("API quota exceeded for related queries")

    p.client_factory = lambda: Quota()
    with pytest.raises(RuntimeError, match="throttled"):
        run(p.collect(CollectContext(http=None, geos=["GB"], keywords=["ai"])))


def test_trending_now_falls_back_to_rss(monkeypatch):
    from fastapi.testclient import TestClient
    from app.api.routers import trending as mod
    from app.factory import create_app

    class TR:
        def trending_now(self, geo=None):
            raise Exception("500 from google")

        def trending_now_by_rss(self, geo=None):
            class I:
                def __init__(self):
                    self.keyword = "arsenal"
            return [I()]

    monkeypatch.setattr(mod, "get_trends_client", lambda: TR())
    mod.request_cache.clear()
    with TestClient(create_app(start_scheduler=False)) as c:
        r = c.get("/api/v1/trending_now?geo=GB")
    assert r.status_code == 200 and r.headers["x-data-source"] == "google-trends-rss-fallback"
    assert r.json()[0]["keyword"] == "arsenal"

    class Dead(TR):
        def trending_now_by_rss(self, geo=None):
            raise Exception("down")

    monkeypatch.setattr(mod, "get_trends_client", lambda: Dead())
    mod.request_cache.clear()
    with TestClient(create_app(start_scheduler=False)) as c:
        assert c.get("/api/v1/trending_now?geo=GB").status_code == 503
