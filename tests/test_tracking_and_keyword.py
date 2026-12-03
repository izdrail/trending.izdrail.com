from app.db.models import QuestionRow
from app.services.tracking import tracked_keywords


def test_tracked_from_env_dedupes(db):
    assert tracked_keywords(db, {"TRACKED_KEYWORDS": "AI, ai ,Bitcoin"}) == ["AI", "Bitcoin"]


def test_keyword_endpoint_includes_related_sections(db):
    from fastapi.testclient import TestClient
    from app.factory import create_app
    r = TestClient(create_app()).get("/api/v2/keyword/nothingherexyz").json()["data"]
    assert r["known"] is False and r["news"] == [] and r["questions"] == [] and r["social"] == []
