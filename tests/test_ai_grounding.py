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


def test_citation_styles_are_not_numbers_but_invented_metrics_still_fail():
    from app.ai.grounding import strip_tags, cited_tags, Evidence, Fact
    ev = "[S576] hackernews: \"Zig\" (score 120, measured)\n[A435] News: \"X\""
    ok = "Zig scored 120 (S576, A435) and also [A435, S576] and S576."
    assert ungrounded_numbers(ok, ev) == []
    assert ungrounded_numbers("Zig is up 87% (S576)", ev) == ["87%"]
    assert ungrounded_numbers("Zig scored 462 [S576]", ev) == ["462"]
    e = Evidence(facts=[Fact("S576", "x", "signal", 576), Fact("A435", "y", "article", 435)])
    assert cited_tags(ok, e) == {"S576", "A435"}
    assert strip_tags("Zig leads (S576, A435).") == "Zig leads."


def test_strip_tags_leaves_no_stray_punctuation():
    from app.ai.grounding import strip_tags
    assert strip_tags("as advised by the NSA (S1, S2),,,,,.") == "As advised by the NSA."


def test_strip_tags_repairs_sentence_start():
    from app.ai.grounding import strip_tags
    assert strip_tags("[T1] indicates a trend. (S2) shows more.") == "Indicates a trend. Shows more."


def test_strip_tags_drops_dangling_conjunction():
    from app.ai.grounding import strip_tags
    assert strip_tags("There are several trending topics, and [T4]. Each has a score.") == "There are several trending topics. Each has a score."
