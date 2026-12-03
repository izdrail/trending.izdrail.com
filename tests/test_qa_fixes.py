from datetime import datetime, timedelta

from fastapi.testclient import TestClient

from app.core.runtime import upstream_error
from app.db.models import Topic
from app.db.repository import save_result
from app.factory import create_app
from app.providers.dto import CollectionResult, MetricType, Signal
from app.services.rollup import rollup_recent


def client():
    return TestClient(create_app(), raise_server_exceptions=False)


def test_trending_with_flat_baseline_then_spike_is_json_safe(db):
    now = datetime.utcnow()
    sigs = [Signal(provider="p", keyword="flat", metric_name="m", metric_type=MetricType.INDEX,
                   value=5 if d else 9, captured_at=now - timedelta(days=d)) for d in range(8)]
    save_result(db, CollectionResult(signals=sigs))
    rollup_recent(db, now)
    for path in ("trending", "rising", "declining"):
        r = client().get(f"/api/v2/{path}?range=30d")
        assert r.status_code == 200, r.text


def test_missing_required_query_params_is_422():
    r = client().get("/api/v1/trending_now_showcase_timeline")
    assert r.status_code == 422 and isinstance(r.json()["detail"], list)


def test_upstream_429_maps_to_503_without_url():
    e = upstream_error(Exception("429 Client Error: Too Many Requests for url: https://trends.google.com/x?secret=1"))
    assert e.status_code == 503 and "google.com" not in e.detail and e.headers["Retry-After"]
    assert upstream_error(KeyError("x")).status_code == 502


def test_ai_find_topic_requires_exact_match(db):
    from app.ai.grounding import find_topic
    db.add(Topic(slug="why-python-3-15-breaks", name="Why Python 3.15 breaks"))
    db.commit()
    assert find_topic(db, "python") is None
    assert find_topic(db, "Why Python 3.15 breaks") is not None
