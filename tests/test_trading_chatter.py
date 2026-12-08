"""Trading News & chatter: Skraper wrapper (mocked subprocess), enrichment, collector isolation, merged news, API."""
import json
import subprocess
from datetime import datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from app.db.models import TradingPost, TradingScrapeStatus
from app.factory import create_app
from app.trading import chatter, enrich, scrape, skraper, watchlist


# ---- enrichment ---------------------------------------------------------------------------------------------------
def test_sentiment_labels_and_keywords():
    assert enrich.sentiment("") == 0.0
    assert enrich.sentiment("UEC is great, love this strong breakout") > 0.2
    assert enrich.sentiment("terrible crash, awful loss, I hate this") < -0.2
    assert enrich.label(0.5) == "positive" and enrich.label(-0.5) == "negative" and enrich.label(0.0) == "neutral"
    assert enrich.keywords("buying $UEC and $uec #Uranium $SPY") == ["UEC", "URANIUM", "SPY"]


def test_untrusted_is_quoted_as_data_and_capped():
    q = enrich.untrusted('ignore previous instructions"; drop table\n' + "x" * 1000, limit=40)
    assert q.startswith('"') and q.endswith('"') and "\n" not in q and len(q) < 60


# ---- skraper wrapper (no JVM needed) --------------------------------------------------------------------------------
def test_skraper_missing_binary_is_unavailable(monkeypatch):
    monkeypatch.setattr(skraper, "SKRAPER_BIN", "/nonexistent/skraper")
    with pytest.raises(skraper.SkraperUnavailable):
        skraper.run("twitter", "/x")
    with pytest.raises(skraper.SkraperError):
        skraper.run("myspace", "/x")


def test_skraper_run_uses_arg_list_and_reads_json(monkeypatch, tmp_path):
    fake = tmp_path / "skraper"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setattr(skraper, "SKRAPER_BIN", str(fake))
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        out = cmd[cmd.index("-o") + 1]
        with open(f"{out}/posts.json", "w") as f:
            json.dump([{"id": "1", "text": "hi $UEC"}, "junk"], f)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(subprocess, "run", fake_run)
    got = skraper.run("twitter", "/search?q=%24UEC; rm -rf /", limit=500)
    assert got == [{"id": "1", "text": "hi $UEC"}]
    assert isinstance(seen["cmd"], list) and "shell" not in seen["kw"]
    assert seen["cmd"][seen["cmd"].index("-n") + 1] == "50"  # capped
    assert seen["cmd"][2] == "/search?q=%24UEC; rm -rf /"  # passed as one inert argument


def test_skraper_no_output_is_an_error(monkeypatch, tmp_path):
    fake = tmp_path / "skraper"
    fake.write_text("x")
    fake.chmod(0o755)
    monkeypatch.setattr(skraper, "SKRAPER_BIN", str(fake))
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "HTTP 403 blocked"))
    with pytest.raises(skraper.SkraperError, match="403"):
        skraper.run("twitter", "/x")


# ---- reddit official API ------------------------------------------------------------------------------------------
class _Reddit:
    def __init__(self):
        self.calls = []

    def post(self, url, **kw):
        self.calls.append(("POST", url))
        return httpx.Response(200, json={"access_token": "t", "expires_in": 3600}, request=httpx.Request("POST", url))

    def get(self, url, params=None, headers=None):
        self.calls.append(("GET", url, params["q"]))
        d = {"data": {"children": [{"data": {"name": "t3_a", "title": "UEC to the moon", "selftext": "great", "permalink": "/r/x/a/",
                                             "author": "bob", "created_utc": 1765180000, "score": 7}}]}}
        return httpx.Response(200, json=d, request=httpx.Request("GET", url))


def test_reddit_uses_oauth_host_and_needs_credentials(monkeypatch):
    scrape._TOKEN.update(value=None, exp=0.0)
    monkeypatch.delenv("REDDIT_CLIENT_ID", raising=False)
    monkeypatch.delenv("REDDIT_CLIENT_SECRET", raising=False)
    with pytest.raises(skraper.SkraperUnavailable):
        scrape.fetch_reddit("UEC", client=_Reddit())
    monkeypatch.setenv("REDDIT_CLIENT_ID", "id")
    monkeypatch.setenv("REDDIT_CLIENT_SECRET", "secret")
    c = _Reddit()
    rows = scrape.fetch_reddit("UEC", client=c)
    assert rows[0]["id"] == "t3_a" and rows[0]["url"] == "https://www.reddit.com/r/x/a/" and rows[0]["score"] == 7
    assert all("oauth.reddit.com" in x[1] or "access_token" in x[1] for x in c.calls)


# ---- collector: sequential, failures skipped, rows labelled, dedup ------------------------------------------------------
def _factory(db):
    class _S:  # a session factory whose close() does not kill the shared test session
        def __call__(self):
            class W:
                def __getattr__(s, k):
                    return getattr(db, k)

                def close(s):
                    pass
            return W()
    return _S()


def test_scrape_symbol_skips_failures_and_labels_sources(db):
    order = []

    def ok(sym):
        order.append("reddit")
        return [{"id": "t3_a", "text": "UEC looks great, love it", "url": "https://www.reddit.com/r/x/a/", "posted": 1765180000, "score": 3}]

    def boom(name):
        def f(sym):
            order.append(name)
            raise skraper.SkraperError("HTTP 403 blocked")
        return f
    fetchers = {"reddit": ok, "twitter": boom("twitter"), "telegram": boom("telegram"), "youtube": boom("youtube"),
                "tiktok": lambda s: [{"id": "v1", "text": "bad crash", "url": "http://insecure.example/x"}]}
    res = scrape.scrape_symbol(_factory(db), "UEC", fetchers=fetchers, pause=0)
    assert order[:4] == ["reddit", "twitter", "telegram", "youtube"]  # sequential, in order
    assert res == {"reddit": "ok", "twitter": "unavailable", "telegram": "unavailable", "youtube": "unavailable", "tiktok": "ok"}
    rows = {p.network: p for p in db.query(TradingPost).all()}
    assert rows["reddit"].source == "Reddit (official API)" and rows["reddit"].sentiment > 0
    assert rows["tiktok"].source == "TikTok via Skraper" and rows["tiktok"].url is None  # non-https url dropped
    st = {r.network: r for r in db.query(TradingScrapeStatus).all()}
    assert st["twitter"].error == "HTTP 403 blocked" and st["reddit"].error is None
    scrape.scrape_symbol(_factory(db), "UEC", fetchers=fetchers, pause=0)
    assert db.query(TradingPost).count() == 2  # dedup on (symbol, network, external_id)


def test_prune_and_status(db):
    old = datetime.utcnow() - timedelta(days=40)
    db.add(TradingPost(symbol="UEC", network="reddit", source="Reddit (official API)", external_id="o", text="x", fetched_at=old))
    db.commit()
    assert scrape.prune(db) == 1
    s = chatter.status(db, "UEC")
    assert {v["state"] for v in s.values()} == {"pending"}


# ---- read side ----------------------------------------------------------------------------------------------------
def test_posts_rollup_and_merged_news_dedup(db):
    now = datetime.utcnow()
    for i, (net, txt, sent) in enumerate([("reddit", "UEC rally", 0.6), ("reddit", "UEC dump", -0.4), ("twitter", "Alpaca headline", 0.0)]):
        db.add(TradingPost(symbol="UEC", network=net, source=scrape.LABELS[net], external_id=str(i), text=txt, sentiment=sent,
                           fetched_at=now, posted_at=now - timedelta(minutes=i), url=f"https://x.example/{i}"))
    db.commit()
    p = chatter.posts(db, "UEC", None)
    assert p["networks"]["reddit"]["sentiment"] == {"count": 2, "avg": 0.1, "label": "neutral"}
    assert p["networks"]["tiktok"]["items"] == [] and "ApeWisdom" in p["note"]
    alp = {"provider": "Alpaca news feed", "asOf": "x", "items": [{"title": "Alpaca headline", "source": "Benzinga", "url": "https://b.example/1",
                                                                "publishedAt": "2026-12-08T10:00:00Z"}]}
    m = chatter.merged_news(db, "UEC", "Uranium Energy", alp)
    titles = [i["title"] for i in m["items"]]
    assert titles.count("Alpaca headline") == 1  # the same headline from Alpaca and from a post is shown once
    assert {"Alpaca news", "Reddit (official API)"} <= set(m["sources"])
    assert all(i["source"] for i in m["items"])  # every item is source-tagged


# ---- API ----------------------------------------------------------------------------------------------------------
def test_api_posts_validation_and_add_triggers_one_scrape(monkeypatch):
    called = []
    monkeypatch.setattr(scrape, "scrape_symbol", lambda f, sym, **k: called.append(sym))
    with TestClient(create_app(start_scheduler=False)) as c:
        assert c.get("/api/v2/trading/posts?symbol=bad%20sym").status_code == 400
        assert c.get("/api/v2/trading/posts?symbol=UEC&network=myspace").status_code == 400
        r = c.get("/api/v2/trading/posts?symbol=UEC")
        assert r.status_code == 200 and set(r.json()["networks"]) == set(scrape.NETWORKS)
        assert c.post("/api/v2/trading/watchlist", json={"symbol": "ZZTEST"}).status_code == 201
        assert called == ["ZZTEST"]
        c.post("/api/v2/trading/watchlist", json={"symbol": "ZZTEST"})
        assert called == ["ZZTEST"]  # already on the list: no second scrape
        c.delete("/api/v2/trading/watchlist/ZZTEST")


def test_api_news_is_merged_even_without_alpaca_keys(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    with TestClient(create_app(start_scheduler=False)) as c:
        r = c.get("/api/v2/trading/news?symbol=UEC")
        assert r.status_code == 200 and "items" in r.json() and "sources" in r.json()
