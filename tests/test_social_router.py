from datetime import datetime

from fastapi.testclient import TestClient

from app.db.models import QuestionRow, SignalRow, Topic, VideoRow
from app.factory import create_app


def test_social_questions_videos_empty_states(db):
    c = TestClient(create_app(start_scheduler=False))
    for path in ("/api/v2/social", "/api/v2/questions", "/api/v2/videos"):
        r = c.get(path)
        assert r.status_code == 200 and r.json()["data"] == []
    assert any(s["provider"] == "hackernews" for s in c.get("/api/v2/social").json()["meta"]["sources"])


def test_social_returns_latest_rows_only(db):
    t = Topic(slug="a", name="a")
    db.add(t); db.flush()
    now = datetime.utcnow().replace(minute=0, second=0, microsecond=0)
    for i, (when, val) in enumerate([(now, 50), (now.replace(year=now.year), 10)]):
        db.add(SignalRow(dedupe_key=f"k{i}", provider="hackernews", topic_id=t.id, keyword=f"post{i}", metric_name="points",
                         metric_type="measured", value=val, captured_at=when if i == 0 else now.replace(hour=0) if now.hour else now))
    db.add(QuestionRow(dedupe_key="q", provider="autocomplete", text="how rust works", keyword="rust", captured_at=now, extra={"source": "google"}))
    db.add(VideoRow(video_id="v", provider="youtube", title="Rust intro", url="https://y.test", views=5, captured_at=now))
    db.commit()
    c = TestClient(create_app(start_scheduler=False))
    d = c.get("/api/v2/social?platform=hackernews").json()["data"]
    assert d and d[0]["value"] == 50 and d[0]["metric_type"] == "measured"
    assert c.get("/api/v2/questions?q=RUST").json()["data"][0]["text"] == "how rust works"
    assert c.get("/api/v2/videos?q=rust").json()["data"][0]["video_id"] == "v"
