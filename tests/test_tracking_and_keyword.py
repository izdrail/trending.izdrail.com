from app.db.models import QuestionRow
from app.services.tracking import tracked_keywords


def test_tracked_from_env_dedupes(db):
    assert tracked_keywords(db, {"TRACKED_KEYWORDS": "AI, ai ,Bitcoin"}) == ["AI", "Bitcoin"]


def test_keyword_endpoint_includes_related_sections(db):
    from fastapi.testclient import TestClient
    from app.factory import create_app
    r = TestClient(create_app()).get("/api/v2/keyword/nothingherexyz").json()["data"]
    assert r["known"] is False and r["news"] == [] and r["questions"] == [] and r["social"] == []


def test_keyword_always_has_contract_fields_even_with_minimal_data(db):
    """Regression: the SPA crashed on .slice of undefined for a topic with one signal (QA P1)."""
    from datetime import datetime
    from fastapi.testclient import TestClient
    from app.db.repository import save_result
    from app.factory import create_app
    from app.providers.dto import CollectionResult, MetricType, Signal
    from app.services.rollup import rollup_recent
    now = datetime.utcnow()
    save_result(db, CollectionResult(signals=[Signal(provider="producthunt", keyword="Amazon Ergo", metric_name="rank",
                                                     metric_type=MetricType.MEASURED, value=3, captured_at=now)]))
    rollup_recent(db, now)
    c = TestClient(create_app())
    for kw in ("Amazon Ergo", "never-seen-xyz"):
        d = c.get(f"/api/v2/keyword/{kw}").json()["data"]
        for k in ("summary_stats", "related", "rising_queries", "geo_breakdown", "providers", "news", "questions", "social"):
            assert k in d, (kw, k)
        assert isinstance(d["related"], list) and isinstance(d["summary_stats"], dict)
