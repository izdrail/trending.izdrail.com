from app.ai.grounding import build_evidence, find_topic, topics_mentioned, ungrounded_numbers
from ai_helpers import seed


def test_evidence_has_tagged_rows_with_sources(db):
    t = seed(db)
    ev = build_evidence(db, t)
    types = {f.type for f in ev.facts}
    assert types == {"signal", "article", "question"}
    assert "latest 60" in ev.render()
    assert all(s["id"] for s in ev.sources())


def test_find_topic_and_mentions(db):
    seed(db)
    assert find_topic(db, "Rust Lang").name == "rust lang"
    assert find_topic(db, "nothing here") is None
    assert [t.name for t in topics_mentioned(db, "why is rust lang growing?")] == ["rust lang"]


def test_number_guard():
    ev = "wikipedia pageviews: latest 60, mean 18.57, change 12.5%"
    assert ungrounded_numbers("Latest is 60 and it rose 12.5%", ev) == []
    assert ungrounded_numbers("It grew 300% to 9,000", ev) == ["300%", "9000"]
    assert ungrounded_numbers("Here are 3 ideas", ev) == []
