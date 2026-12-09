"""Step 4 tests: insights rules + AI grounding filters, content ideas, alerts, IndexNow."""
import json
from datetime import datetime, timezone

import pytest
from sqlalchemy import text

from app.traffic import dates as d
from app.traffic import models as m
from app.traffic.services import alerts, content_ideas, indexnow, insights

RNG = ("2026-11-01", "2026-11-28")
NOW = datetime(2026, 11, 29, tzinfo=timezone.utc)


def _website(db, domain="example.com", synced="2026-11-28T00:00:00Z"):
    w = m.TrWebsite(domain=domain, display_name=domain, active=1,
                    last_synced_at=datetime.fromisoformat(synced.replace("Z", "+00:00")) if synced else None)
    db.add(w)
    db.commit()
    db.execute(text("INSERT INTO tr_website_provider_mappings (website_id, provider, external_id) VALUES (:wid, 'gsc', 'x')"),
               {"wid": w.id})
    db.execute(text("INSERT INTO tr_website_provider_mappings (website_id, provider, external_id) VALUES (:wid, 'ga4', 'y')"),
               {"wid": w.id})
    db.commit()
    return w


def _gsc_query(db, wid, day, query, clicks, impressions, position):
    db.execute(text("""INSERT INTO tr_gsc_queries (website_id, date, source, query, clicks, impressions, ctr, position)
        VALUES (:wid, :day, 'gsc', :q, :c, :i, :ctr, :p)"""),
        {"wid": wid, "day": day, "q": query, "c": clicks, "i": impressions,
         "ctr": clicks / impressions if impressions else 0, "p": position})


# ---------- grounding filters ----------

def test_expected_ctr_bands():
    assert insights.expected_ctr(1.0) == 0.25
    assert insights.expected_ctr(4.0) == 0.05
    assert insights.expected_ctr(8.0) == 0.02
    assert insights.expected_ctr(30.0) == 0.005


def test_ungrounded_numbers_ignores_allowed_and_small():
    assert insights.ungrounded_numbers("clicks fell 47% to 1,234", "47% 1234") == []
    assert insights.ungrounded_numbers("position 2 improved", "nothing") == []  # 0-2 always allowed
    assert insights.ungrounded_numbers("gained 350 clicks", "100 clicks") == ["350"]


def test_clean_ai_text_strips_wrappers():
    assert insights.clean_ai_text("Here's the rewritten version:\n* **Clicks fell.** More") == "Clicks fell. More"
    assert insights.clean_ai_text('"quoted title"') == "quoted title"


def test_ungrounded_claims_flags_invented_causes_and_names():
    allowed = "example.com clicks dropped from 100 to 40"
    assert "bots" in insights.ungrounded_claims("bots caused the drop", allowed)
    assert "google" in insights.ungrounded_claims("Google rolled out an update", allowed)
    assert insights.ungrounded_claims("clicks dropped from 100 to 40 on example.com", allowed) == []


def test_accept_ai_wording_rejects_invention():
    allowed = "Title clicks 100 to 40 (-60.0%)"
    assert insights.accept_ai_wording("Clicks fell from 100 to 40, a 60.0% drop.", allowed) is not None
    assert insights.accept_ai_wording("Clicks fell 73% after a Google update.", allowed) is None
    assert insights.accept_ai_wording("", allowed) is None
    assert insights.accept_ai_wording("x" * 901, allowed) is None


# ---------- insights rules ----------

def test_insights_clicks_drop_and_page2_opportunity(db):
    w = _website(db)
    prev = d.previous_range(RNG)
    for i in range(28):
        _gsc_query(db, w.id, d.add_days(prev[0], i), "red shoes", 4, 100, 3.0)   # prev: 112 clicks
        _gsc_query(db, w.id, d.add_days(RNG[0], i), "red shoes", 1, 100, 3.0)     # cur: 28 clicks (-75%)
        _gsc_query(db, w.id, d.add_days(RNG[0], i), "blue hats", 0, 60, 14.0)     # page-2 opportunity
        _gsc_query(db, w.id, d.add_days(RNG[0], i), "green coats", 0, 60, 15.0)
    db.commit()
    ev = insights.rule_based_evidence(db, RNG, now=NOW)
    kinds = {(e["kind"], e["metric"]) for e in ev}
    assert ("anomaly", "clicks") in kinds
    drop = next(e for e in ev if e["kind"] == "anomaly" and e["metric"] == "clicks")
    assert drop["severity"] == "high"  # -75% <= -50%
    assert drop["figures"]["current"] == 28 and drop["figures"]["previous"] == 112
    assert ("opportunity", "position") in kinds


def test_generate_insights_rules_only_stores_rows(db):
    w = _website(db)
    for i in range(28):
        _gsc_query(db, w.id, d.add_days(RNG[0], i), f"topic query {i % 3}", 1, 60, 14.0)
    db.commit()
    n = insights.generate_insights(db, RNG, use_ai=False)
    rows = db.execute(text("SELECT * FROM tr_insights")).mappings().all()
    assert n == len(rows) and n > 0
    assert all(r["source"] == "rules" for r in rows)
    assert rows[0]["snapshot_ref"].startswith(RNG[0])
    # regenerate replaces, not appends
    insights.generate_insights(db, RNG, use_ai=False)
    assert db.execute(text("SELECT COUNT(*) n FROM tr_insights")).scalar() == n
    listing = insights.list_insights(db, w.id, 50, 0)
    assert listing["total"] == n and listing["rows"][0]["website_domain"] == "example.com"


def test_generate_insights_ai_reword_grounded_and_ungrounded(db):
    w = _website(db)
    prev = d.previous_range(RNG)
    for i in range(28):
        _gsc_query(db, w.id, d.add_days(prev[0], i), "red shoes", 4, 100, 3.0)
        _gsc_query(db, w.id, d.add_days(RNG[0], i), "red shoes", 1, 100, 3.0)
    db.commit()

    def grounded(prompt):
        return "Clicks fell from 112 to 28. Check the pages behind red shoes."

    n = insights.generate_insights(db, RNG, use_ai=True, complete=grounded)
    srcs = [r[0] for r in db.execute(text("SELECT source FROM tr_insights")).all()]
    assert "ai" in srcs  # high-severity item reworded

    def ungrounded(prompt):
        return "Clicks fell 91% because of a Google core update."

    insights.generate_insights(db, RNG, use_ai=True, complete=ungrounded)
    srcs = [r[0] for r in db.execute(text("SELECT source FROM tr_insights")).all()]
    assert set(srcs) == {"rules"}  # invented numbers and causes rejected


# ---------- content ideas ----------

def test_idea_title_shapes():
    assert content_ideas.idea_title("how do solar panels work", "page2") == \
        "How do solar panels work? A Step-by-Step Answer"
    assert content_ideas.idea_title("best solar panels", "gap") == "Best Solar Panels: Options Compared"
    assert content_ideas.idea_title("solar panel cleaning", "low_ctr") == "Solar Panel Cleaning: What You Need to Know"
    assert content_ideas.idea_title("solar grants", "rising") == "Solar Grants: A Complete Guide"


def test_content_ideas_page2_and_brand_excluded(db):
    w = _website(db, domain="solarpanels.com")
    for i in range(28):
        _gsc_query(db, w.id, d.add_days(RNG[0], i), "solar panel grants", 1, 60, 14.0)   # page2 idea
        _gsc_query(db, w.id, d.add_days(RNG[0], i), "solarpanels company", 5, 100, 1.0)  # brand: excluded
    db.commit()
    ideas = content_ideas.content_idea_candidates(db, RNG)
    assert any(i["kind"] == "page2" and i["targetQuery"] == "solar panel grants" for i in ideas)
    assert all("solarpanels" not in i["targetQuery"] for i in ideas)
    n = content_ideas.generate_content_ideas(db, RNG, use_ai=False)
    assert n == db.execute(text("SELECT COUNT(*) n FROM tr_content_ideas")).scalar()
    listing = content_ideas.list_content_ideas(db, None, 50, 0)
    assert listing["rows"][0]["website_domain"] == "solarpanels.com"


# ---------- alerts ----------

def _daily_gsc(db, wid, day, clicks):
    db.execute(text("""INSERT INTO tr_daily_gsc_metrics (website_id, date, source, clicks, impressions, ctr, position)
        VALUES (:wid, :day, 'gsc', :c, 1000, 0.1, 5.0)"""), {"wid": wid, "day": day, "c": clicks})


def test_alert_rule_evaluate_dedupe_and_status(db):
    w = _website(db)
    end = d.add_days(d.today(), -1)
    for i in range(7):
        _daily_gsc(db, w.id, d.add_days(end, -i), 10)        # current window: 70
        _daily_gsc(db, w.id, d.add_days(end, -7 - i), 40)    # previous window: 280 -> -75%
    db.commit()
    rid = alerts.create_rule(db, {"name": "clicks drop", "metric": "clicks", "condition": "pct_drop",
                                  "threshold": 20, "window_days": 7, "severity": "warning"})
    assert alerts.evaluate_rules(db) == 1
    assert alerts.evaluate_rules(db) == 0  # same fingerprint: no duplicate
    rows = alerts.list_alerts(db, "open", 50, 0)
    assert rows["total"] == 1
    alert_id = rows["rows"][0]["id"]
    assert "clicks dropped" in rows["rows"][0]["title"]
    assert alerts.set_alert_status(db, alert_id, "acknowledged")
    assert alerts.list_alerts(db, "open", 50, 0)["total"] == 0
    assert alerts.set_alert_status(db, alert_id, "resolved")
    assert alerts.delete_rule(db, rid)
    assert alerts.delete_rule(db, rid) is False


def test_alert_stale_sync_rule(db):
    w = _website(db, synced=None)
    alerts.create_rule(db, {"name": "stale", "metric": "clicks", "condition": "stale_sync",
                            "threshold": 24, "window_days": 7, "severity": "warning"})
    assert alerts.evaluate_rules(db) == 1
    row = alerts.list_alerts(db, None, 50, 0)["rows"][0]
    assert "sync stale" in row["title"]


def test_notify_pending_no_channels_marks_nothing(db):
    w = _website(db)
    alerts.raise_alert(db, None, w.id, "warning", "t", "d", "fp-1")
    assert alerts.notify_pending(db) == 0
    assert db.execute(text("SELECT notified_at FROM tr_alerts")).scalar() is None


# ---------- IndexNow ----------

def test_indexnow_key_lifecycle(db):
    w = _website(db)
    k1 = indexnow.get_or_create_key(db, w.id)
    assert indexnow.is_valid_key(k1["key"])
    assert indexnow.get_or_create_key(db, w.id)["key"] == k1["key"]  # idempotent
    k2 = indexnow.rotate_key(db, w.id)
    assert k2["key"] != k1["key"] and k2["verified_at"] is None
    with pytest.raises(indexnow.IndexNowError):
        indexnow.rotate_key(db, w.id, "bad key!")
    with pytest.raises(indexnow.IndexNowError):
        indexnow.get_or_create_key(db, 99999)


def test_indexnow_clean_urls():
    out = indexnow.clean_urls("example.com", [
        "https://example.com/a#frag", "https://example.com/a", "https://www.example.com/b",
        "http://other.com/c", "ftp://example.com/d", "not a url", "",
    ])
    assert out["urls"] == ["https://example.com/a", "https://www.example.com/b"]
    reasons = [r["reason"] for r in out["rejected"]]
    assert any("host must be" in r for r in reasons)
    assert any("only http(s)" in r for r in reasons)


def test_indexnow_submit_blocked_until_verified(db):
    w = _website(db)
    with pytest.raises(indexnow.IndexNowError) as e:
        indexnow.submit_urls(db, w.id, ["https://example.com/a"])
    assert e.value.status == 409
    with pytest.raises(indexnow.IndexNowError):
        indexnow.submit_urls(db, w.id, ["https://example.com/a"], endpoint="https://evil.example/indexnow")


def test_indexnow_sitemap_child_host_restricted(monkeypatch):
    root = (
        '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        "<sitemap><loc>https://example.com/sitemap-pages.xml</loc></sitemap>"
        "<sitemap><loc>https://www.example.com/sitemap-posts.xml</loc></sitemap>"
        "<sitemap><loc>http://example.com/sitemap-http.xml</loc></sitemap>"
        "<sitemap><loc>https://evil.example.org/sitemap.xml</loc></sitemap>"
        "<sitemap><loc>https://example.com.evil.org/sitemap.xml</loc></sitemap>"
        "<sitemap><loc>https://example.com./sitemap-dot.xml</loc></sitemap>"
        "</sitemapindex>"
    )
    pages = '<urlset><url><loc>https://example.com/a</loc></url></urlset>'
    posts = '<urlset><url><loc>https://www.example.com/b</loc></url></urlset>'
    dot = '<urlset><url><loc>https://example.com/c</loc></url></urlset>'
    calls = []

    def fake_fetch(url, timeout, ua):
        calls.append(url)
        if url == "https://example.com/sitemap.xml":
            return 200, root
        if url.endswith("sitemap-pages.xml"):
            return 200, pages
        if url.endswith("sitemap-posts.xml"):
            return 200, posts
        if url.endswith("sitemap-dot.xml"):
            return 200, dot
        return 200, "<urlset></urlset>"

    monkeypatch.setattr(indexnow, "_fetch", fake_fetch)
    urls = indexnow.sitemap_urls("example.com")
    assert urls == ["https://example.com/a", "https://www.example.com/b", "https://example.com/c"]
    fetched_children = calls[1:]
    assert all(c.startswith("https://") for c in fetched_children)
    assert all("evil" not in c for c in fetched_children)


def test_indexnow_sitemap_child_host_restricted_www_domain(monkeypatch):
    root = (
        "<sitemapindex>"
        "<sitemap><loc>https://example.com/sitemap-pages.xml</loc></sitemap>"
        "<sitemap><loc>https://www.example.com/sitemap-posts.xml</loc></sitemap>"
        "<sitemap><loc>https://cdn.example.com/sitemap-media.xml</loc></sitemap>"
        "</sitemapindex>"
    )
    body = '<urlset><url><loc>https://example.com/a</loc></url></urlset>'
    calls = []

    def fake_fetch(url, timeout, ua):
        calls.append(url)
        if url == "https://www.example.com/sitemap.xml":
            return 200, root
        return 200, body

    monkeypatch.setattr(indexnow, "_fetch", fake_fetch)
    urls = indexnow.sitemap_urls("www.example.com")
    assert urls == ["https://example.com/a", "https://example.com/a"]
    assert not any("cdn.example.com" in c for c in calls)
