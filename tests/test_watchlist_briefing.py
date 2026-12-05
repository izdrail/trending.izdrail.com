"""#82 daily AI briefing, #83 watchlist/alerts/digest, #84 runtime-blocked surfacing."""
import asyncio
import xml.etree.ElementTree as ET
from datetime import datetime

from fastapi.testclient import TestClient

from ai_helpers import llm_transport, seed
from app.ai import briefing as briefing_mod
from app.ai.client import OllamaClient
from app.db.models import AIInsight, Alert, WatchlistKeyword
from app.factory import create_app
from app.jobs.scheduler import Scheduler
from app.providers.base import Capabilities, Provider
from app.providers.dto import CollectionResult
from app.services import watchlist as wl
from app.services.digest import build_digest, render_markdown, render_rss
from app.services.rollup import rollup_recent
from app.services.tracking import tracked_keywords
from app.db.session import SessionLocal


def run(c):
    return asyncio.run(c)


def _spiking_topic(db, name="rust lang"):
    t = seed(db, name=name)  # values (10,11,10,12,11,10,60): last day is anomalous
    rollup_recent(db)
    return t


# ---- watchlist CRUD + tracking ----

def test_watchlist_add_list_remove(db):
    with TestClient(create_app(start_scheduler=False)) as c:
        r = c.post("/api/v2/watchlist", json={"keyword": "rust lang"})
        assert r.status_code == 200 and r.json()["data"]["slug"] == "rust-lang"
        r = c.post("/api/v2/watchlist", json={"keyword": "Rust Lang"})  # case-insensitive duplicate
        assert r.status_code == 200
        items = c.get("/api/v2/watchlist").json()["data"]
        assert [i["keyword"] for i in items] == ["rust lang"]
        assert c.delete("/api/v2/watchlist/rust%20lang").status_code == 200
        assert c.delete("/api/v2/watchlist/rust%20lang").status_code == 404
        assert c.get("/api/v2/watchlist").json()["data"] == []


def test_watchlist_keyword_is_tracked(db):
    wl.add_keyword(db, "rust lang")
    assert "rust lang" in tracked_keywords(db, {})


# ---- spike alerts ----

def test_spike_alert_once_per_day(db):
    _spiking_topic(db)
    wl.add_keyword(db, "rust lang")
    first = wl.detect_spikes(db)
    assert len(first) == 1
    a = first[0]
    assert a.kind == "spike" and a.slug == "rust-lang" and "spiking" in a.message
    assert wl.detect_spikes(db) == []  # same day: deduped


def test_no_alert_for_unwatched_or_calm_topic(db):
    _spiking_topic(db)
    assert wl.detect_spikes(db) == []  # not watched
    wl.add_keyword(db, "rust lang")
    seed(db, name="quiet topic", values=(10, 10, 11, 10, 11, 10, 10))
    rollup_recent(db)
    wl.add_keyword(db, "quiet topic")
    alerts = wl.detect_spikes(db)
    assert [a.slug for a in alerts] == ["rust-lang"]


def test_alerts_api_and_mark_read(db):
    _spiking_topic(db)
    wl.add_keyword(db, "rust lang")
    wl.detect_spikes(db)
    with TestClient(create_app(start_scheduler=False)) as c:
        data = c.get("/api/v2/alerts").json()["data"]
        assert data["unread"] == 1 and data["items"][0]["keyword"] == "rust lang"
        marked = c.post("/api/v2/alerts/read", json={}).json()["data"]["marked"]
        assert marked == 1
        assert c.get("/api/v2/alerts").json()["data"]["unread"] == 0


# ---- digest ----

def test_digest_markdown_and_rss(db):
    _spiking_topic(db)
    wl.add_keyword(db, "rust lang")
    wl.detect_spikes(db)
    d = build_digest(db)
    assert d["date"] and any(a["keyword"] == "rust lang" for a in d["alerts"])
    md = render_markdown(d)
    assert "rust lang" in md and "Trends digest" in md
    rss = render_rss(d)
    root = ET.fromstring(rss)
    assert root.tag == "rss" and root.find("channel") is not None
    with TestClient(create_app(start_scheduler=False)) as c:
        r = c.get("/api/v2/digest?format=markdown")
        assert r.status_code == 200 and "rust lang" in r.text
        r = c.get("/api/v2/digest?format=rss")
        assert r.status_code == 200 and r.text.startswith("<?xml")
        r = c.get("/api/v2/digest")
        assert r.status_code == 200 and "movers" in r.json()["data"]


# ---- daily briefing ----

def test_briefing_endpoint_empty_then_generated(db):
    seed(db)
    rollup_recent(db)
    with TestClient(create_app(start_scheduler=False)) as c:
        assert c.get("/api/v2/ai/briefing").json()["data"] is None
    client = OllamaClient(transport=llm_transport("Rust lang leads the board today."))
    payload = run(briefing_mod.generate_daily(db, client=client))
    assert payload["text"] == "Rust lang leads the board today."
    assert payload["llm_status"] == "ok" and payload["topics"]
    with TestClient(create_app(start_scheduler=False)) as c:
        data = c.get("/api/v2/ai/briefing").json()["data"]
        assert data["text"] == "Rust lang leads the board today." and data["generated_at"]


def test_briefing_model_down_stores_deterministic_fallback(db, monkeypatch):
    seed(db)
    rollup_recent(db)
    monkeypatch.setenv("AI_ENABLED", "false")
    payload = run(briefing_mod.generate_daily(db))
    assert payload["llm_status"].startswith("unavailable")
    assert "Leading today" in payload["text"] and "rust lang" in payload["text"]


def test_daily_insights_run_once_per_day(db, monkeypatch):
    seed(db)
    rollup_recent(db)
    monkeypatch.setenv("AI_ENABLED", "false")
    sch = Scheduler(SessionLocal, env={"AI_DAILY_INSIGHTS_ENABLED": "true", "AI_DAILY_INSIGHTS_HOUR": "6"})
    now = datetime.utcnow().replace(hour=9)
    assert run(sch.maybe_daily_insights(now)) is True
    assert run(sch.maybe_daily_insights(now)) is False  # already ran today
    assert db.query(AIInsight).filter(AIInsight.kind == "briefing").count() == 1
    sch2 = Scheduler(SessionLocal, env={"AI_DAILY_INSIGHTS_ENABLED": "false"})
    assert run(sch2.maybe_daily_insights(now)) is False


# ---- #84 runtime-blocked surfacing ----

def test_runtime_blocked_provider_shows_proxy_hint(db, clean_registry):
    from app.db.models import ProviderRun

    class R(Provider):
        name, display_name = "reddit", "Reddit"
        capabilities = Capabilities(trending=True)

        async def collect(self, ctx):
            return CollectionResult()

    clean_registry.register(R)
    now = datetime.utcnow()
    for i in range(3):
        db.add(ProviderRun(provider="reddit", started_at=now, finished_at=now, status="failed", items=0,
                           error="RuntimeError: reddit blocked or unavailable: popular json: reddit -> 403"))
    db.commit()
    with TestClient(create_app(start_scheduler=False)) as c:
        data = {p["name"]: p for p in c.get("/api/v1/providers").json()["providers"]}
    r = data["reddit"]
    assert r["runtime_blocked"] is True
    assert "REDDIT_PROXY" in r["blocker"] and "403" in r["blocker"]


def test_healthy_provider_not_marked_runtime_blocked(db, clean_registry):
    from app.db.models import ProviderRun

    class A(Provider):
        name, display_name = "a", "A"
        capabilities = Capabilities(news=True)

        async def collect(self, ctx):
            return CollectionResult()

    clean_registry.register(A)
    now = datetime.utcnow()
    db.add(ProviderRun(provider="a", started_at=now, finished_at=now, status="ok", items=1))
    db.commit()
    with TestClient(create_app(start_scheduler=False)) as c:
        data = {p["name"]: p for p in c.get("/api/v1/providers").json()["providers"]}
    assert data["a"]["runtime_blocked"] is False


def test_rate_limited_provider_surfaced_without_proxy_hint(db, clean_registry):
    """#86: sustained 429s read as rate limited (longer interval, earlier data kept), never a proxy suggestion."""
    from app.db.models import ProviderRun

    class G(Provider):
        name, display_name = "gdelt", "GDELT"
        capabilities = Capabilities(news=True)

        async def collect(self, ctx):
            return CollectionResult()

    clean_registry.register(G)
    now = datetime.utcnow()
    for i in range(4):
        db.add(ProviderRun(provider="gdelt", started_at=now, finished_at=now, status="failed", items=0,
                           error="RuntimeError: AI: GET https://api.gdeltproject.org/api/v2/doc/doc -> 429"))
    db.commit()
    with TestClient(create_app(start_scheduler=False)) as c:
        data = {p["name"]: p for p in c.get("/api/v1/providers").json()["providers"]}
    g = data["gdelt"]
    assert g["runtime_blocked"] is True
    assert "Rate limited" in g["blocker"] and "PROXY" not in g["blocker"]


def test_gdelt_runs_on_a_long_interval():
    from app.providers.impl.gdelt import GdeltProvider
    assert GdeltProvider.default_interval_minutes >= 480
