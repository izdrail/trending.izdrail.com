import asyncio

import httpx
import pytest

from app.providers.base import CollectContext, ProviderStatus
from app.providers.dto import MetricType
from app.providers.http import HttpClient
from app.providers.registry import discover, get_provider, provider_status


async def _ns(_):
    return None


def ctx(handler, **kw):
    return CollectContext(http=HttpClient(transport=httpx.MockTransport(handler), sleep=_ns), **kw)


def run(c):
    return asyncio.run(c)


discover()
ATOM = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>yt:video:abc123</id><title>First &amp; best</title>
<link rel="alternate" href="https://example.test/a"/><published>2026-12-03T10:00:00+00:00</published>
<author><name>Maker</name></author></entry></feed>"""


def test_wikipedia_top_skips_special_pages_and_sets_ua():
    seen = {}

    def h(req):
        seen["ua"] = req.headers["user-agent"]
        return httpx.Response(200, json={"items": [{"articles": [
            {"article": "Main_Page", "views": 9, "rank": 1},
            {"article": "Special:Search", "views": 8, "rank": 2},
            {"article": "Elon_Musk", "views": 1000, "rank": 3}]}]})

    r = run(get_provider("wikipedia").collect(ctx(h)))
    assert [s.keyword for s in r.signals] == ["Elon Musk"]
    assert r.signals[0].metric_type == MetricType.MEASURED and r.signals[0].value == 1000
    assert "trending.izdrail.com" in seen["ua"]


def test_wikipedia_search_daily_series():
    h = lambda req: httpx.Response(200, json={"items": [{"timestamp": "2026120100", "views": 5}, {"timestamp": "2026120200", "views": 7}]})
    r = run(get_provider("wikipedia").search(ctx(h), "Python language"))
    assert [s.value for s in r.signals] == [5, 7] and r.signals[0].captured_at.day == 1


def test_hackernews_points():
    h = lambda req: httpx.Response(200, json={"hits": [
        {"objectID": "1", "title": "Show HN: X", "url": "https://x.test", "points": 120, "num_comments": 30, "author": "a", "created_at": "t"},
        {"objectID": "2", "title": None}]})
    r = run(get_provider("hackernews").collect(ctx(h)))
    assert len(r.signals) == 1 and r.signals[0].value == 120
    assert r.signals[0].extra["discussion_url"].endswith("id=1")


def test_stackexchange_unescapes_titles():
    h = lambda req: httpx.Response(200, json={"items": [{"title": "How &amp; why?", "score": 4, "link": "https://so.test/q", "tags": ["python"]}]})
    r = run(get_provider("stackexchange").collect(ctx(h)))
    assert r.signals[0].keyword == "How & why?" and len(r.signals) == 3


def test_lobsters_and_producthunt():
    lob = lambda req: httpx.Response(200, json=[{"title": "T", "url": "https://l.test", "score": 30, "comment_count": 2, "tags": ["go"], "comments_url": "https://lobste.rs/s/x"}])
    r = run(get_provider("lobsters").collect(ctx(lob)))
    assert r.signals[0].value == 30
    ph = run(get_provider("producthunt").collect(ctx(lambda req: httpx.Response(200, text=ATOM))))
    assert ph.signals[0].keyword == "First & best" and ph.signals[0].source_url == "https://example.test/a"


def test_mastodon_history():
    h = lambda req: httpx.Response(200, json=[{"name": "ai", "url": "https://m.test/tags/ai", "history": [
        {"day": "1764720000", "uses": "10", "accounts": "4"}, {"day": "1764633600", "uses": "7", "accounts": "3"}]}])
    r = run(get_provider("mastodon").collect(ctx(h)))
    assert [s.value for s in r.signals] == [10, 7] and r.signals[0].keyword == "#ai"


def test_bluesky_rank_and_link():
    h = lambda req: httpx.Response(200, json={"topics": [{"topic": "Budget", "link": "/search?q=Budget"}, {"topic": " "}]})
    r = run(get_provider("bluesky").collect(ctx(h)))
    assert len(r.signals) == 1 and r.signals[0].value == 1 and r.signals[0].source_url.startswith("https://bsky.app/")


REDDIT_JSON = {"data": {"children": [
    {"data": {"title": "T1", "permalink": "/r/x/comments/1/t1/", "score": 4200, "num_comments": 7, "selftext": "BODY"}},
    {"data": {"title": "nsfw", "permalink": "/r/x/comments/2/n/", "score": 9, "over_18": True}}]}}


def test_reddit_json_stores_title_link_score_only():
    r = run(get_provider("reddit").collect(ctx(lambda req: httpx.Response(200, json=REDDIT_JSON))))
    assert len(r.signals) == 6
    s = r.signals[0]
    assert s.metric_name == "score" and s.value == 4200 and s.source_url == "https://www.reddit.com/r/x/comments/1/t1/"
    assert set(s.extra) == {"subreddit", "comments"} and "BODY" not in str(s)


def test_reddit_falls_back_to_rss_on_non_blocking_json_error():
    def h(req):
        return httpx.Response(200, text=ATOM) if req.url.path.endswith(".rss") else httpx.Response(404)

    c = ctx(h)
    c.http.retries = 0
    r = run(get_provider("reddit").collect(c))
    assert r.signals and r.signals[0].metric_name == "rank"


def test_reddit_blocked_stops_quickly_and_raises():
    calls = []

    def h(req):
        calls.append(str(req.url))
        return httpx.Response(403)

    c = ctx(h)
    c.http.retries = 0
    with pytest.raises(RuntimeError, match="blocked"):
        run(get_provider("reddit").collect(c))
    assert len(calls) == 1  # no sibling endpoint, no next subreddit


def test_autocomplete_questions_deduped():
    def h(req):
        q = req.url.params["q"]
        return httpx.Response(200, json=[q, [f"{q} works", f"{q} works", "unrelated thing"]])

    r = run(get_provider("autocomplete").search(ctx(h), "rust"))
    texts = [q.text for q in r.questions]
    assert "what rust works" in texts and len(texts) == len(set(t.lower() for t in texts))
    assert all("rust" in t for t in texts)
    assert run(get_provider("autocomplete").collect(ctx(h))).questions == []  # no tracked keywords


def test_youtube_unavailable_without_key_and_parses_with_key():
    p = get_provider("youtube")
    assert provider_status(p, {}) == ProviderStatus.UNAVAILABLE
    assert provider_status(p, {"YOUTUBE_API_KEY": "k"}) == ProviderStatus.AVAILABLE

    def h(req):
        assert req.url.params["key"] == "k" and req.url.params["regionCode"] == "GB"
        return httpx.Response(200, json={"items": [{"id": "v1", "snippet": {"title": "T", "channelTitle": "C", "publishedAt": "2026-12-03T10:00:00Z", "categoryId": "28"},
                                                    "statistics": {"viewCount": "1000", "likeCount": "5"}}]})

    r = run(p.collect(ctx(h, geos=["GB"], env={"YOUTUBE_API_KEY": "k"})))
    assert r.videos[0].views == 1000 and r.videos[0].category == "technology" and r.videos[0].geo == "GB"


def test_youtube_rss_fallback():
    p = get_provider("youtube_rss")
    assert run(p.collect(ctx(lambda r: httpx.Response(500)))).videos == []
    r = run(p.collect(ctx(lambda req: httpx.Response(200, text=ATOM), env={"YOUTUBE_CHANNEL_IDS": "UC1"})))
    assert r.videos[0].video_id == "abc123" and r.videos[0].channel == "Maker"


@pytest.mark.parametrize("name", ["x", "tiktok", "instagram", "facebook", "threads", "linkedin", "pinterest", "quora", "bing"])
def test_blocked_stubs(name):
    p = get_provider(name)
    assert provider_status(p, {}) == ProviderStatus.BLOCKED and p.blocker
    with pytest.raises(RuntimeError):
        run(p.collect(ctx(lambda r: httpx.Response(200))))


def test_devto_merges_top_and_rising_and_keeps_link_only():
    seen = []

    def h(req):
        seen.append(dict(req.url.params))
        if req.url.params.get("state") == "rising":
            return httpx.Response(200, json=[
                {"id": 1, "title": "Both lists", "url": "https://dev.to/a/1", "public_reactions_count": 10, "tag_list": ["ai"]},
                {"id": 2, "title": "Only rising", "url": "https://dev.to/a/2", "public_reactions_count": 3,
                 "tag_list": "go, web", "body_markdown": "SECRET BODY"}])
        return httpx.Response(200, json=[
            {"id": 1, "title": "Both lists", "url": "https://dev.to/a/1", "public_reactions_count": 10, "tag_list": ["ai"],
             "comments_count": 4}, {"id": 3, "title": "", "url": "x"}])

    r = run(get_provider("devto").collect(ctx(h)))
    by = {s.keyword: s for s in r.signals}
    assert set(by) == {"Both lists", "Only rising"}
    assert by["Both lists"].metric_type == MetricType.MEASURED and by["Both lists"].extra["feeds"] == ["top", "rising"]
    assert by["Only rising"].extra["tags"] == ["go", "web"]
    assert "SECRET BODY" not in str(by["Only rising"].extra)
    assert {"top": "1", "per_page": "30"} in seen
    assert provider_status(get_provider("devto")) == ProviderStatus.AVAILABLE


def test_youtube_batch_dedupes_same_video_across_geos_and_searches_tracked_keywords(db):
    import app.providers.impl.youtube as yt
    from app.db.repository import save_result
    yt._last_search.clear()
    seen = []

    def h(req):
        u = req.url
        seen.append(u.path)
        if u.path.endswith("/search"):
            return httpx.Response(200, json={"items": [{"id": {"videoId": "v1"}}]})
        return httpx.Response(200, json={"items": [{"id": "v1", "snippet": {"title": "T"}, "statistics": {"viewCount": "9"}}]})

    c = ctx(h, geos=["GB", "US"], keywords=["rust", "go", "zig", "c", "d"], env={"YOUTUBE_API_KEY": "k"})
    r = run(get_provider("youtube").collect(c))
    assert seen.count("/youtube/v3/search") == 3  # capped by YOUTUBE_SEARCH_MAX_KEYWORDS
    save_result(db, r)  # same video in both geos and in search results must not violate the unique key
    from app.db.models import VideoRow
    assert db.query(VideoRow).filter_by(video_id="v1").count() == 1
    # second run inside the search interval skips the expensive search.list calls
    seen.clear()
    run(get_provider("youtube").collect(c))
    assert "/youtube/v3/search" not in seen


def test_wikipedia_category_from_short_description_and_failure_is_harmless():
    def h(req):
        if "api.php" in str(req.url):
            return httpx.Response(200, json={"query": {
                "normalized": [{"from": "Michael_Caine", "to": "Michael Caine"}],
                "pages": {"1": {"title": "Michael Caine", "description": "English actor (1933-2026)"},
                          "2": {"title": "Friday", "description": "Day of the week"}}}})
        return httpx.Response(200, json={"items": [{"articles": [
            {"article": "Michael_Caine", "views": 900, "rank": 1}, {"article": "Friday", "views": 800, "rank": 2}]}]})

    r = run(get_provider("wikipedia").collect(ctx(h)))
    cats = {s.keyword: s.category for s in r.signals}
    assert cats == {"Michael Caine": "entertainment", "Friday": None}

    def broken(req):
        if "api.php" in str(req.url):
            return httpx.Response(500)
        return httpx.Response(200, json={"items": [{"articles": [{"article": "Elon_Musk", "views": 5, "rank": 1}]}]})

    r2 = run(get_provider("wikipedia").collect(ctx(broken)))
    assert [s.keyword for s in r2.signals] == ["Elon Musk"] and r2.signals[0].category is None


def test_reddit_uses_app_only_oauth_when_credentials_set():
    import app.providers.impl.reddit as rd
    rd._TOKEN.update(value=None, exp=0.0)
    seen = []

    def h(req):
        seen.append((req.method, str(req.url.host), req.headers.get("authorization", "")[:6]))
        if req.url.host == "www.reddit.com":
            return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
        return httpx.Response(200, json=REDDIT_JSON)

    c = ctx(h, env={"REDDIT_CLIENT_ID": "id", "REDDIT_CLIENT_SECRET": "sec"})
    r = run(get_provider("reddit").collect(c))
    assert r.signals and r.signals[0].metric_name == "score"
    assert seen[0] == ("POST", "www.reddit.com", "Basic ") and ("GET", "oauth.reddit.com", "Bearer") in seen
    assert all(h_ != "old.reddit.com" for _, h_, _ in seen)
    rd._TOKEN.update(value=None, exp=0.0)
