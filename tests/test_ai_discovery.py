from app.ai.discovery import cluster_topics, detect, discover, similar
from ai_helpers import seed


def test_similar_and_cluster():
    assert similar("Rust lang", "rust language")
    assert similar("ai agents", "AI agent")
    assert not similar("apple stock", "apple pie recipe")
    cl = cluster_topics([{"topic": "ai agents", "score": 5}, {"topic": "AI agent", "score": 9}, {"topic": "bitcoin", "score": 1}])
    assert [c["lead"] for c in cl] == ["AI agent", "bitcoin"] and cl[0]["size"] == 2


def test_detect_flags_spike_with_source(db):
    seed(db)
    res = detect(db, "30d")
    assert res and res[0]["anomaly"] and res[0]["zscore"] >= 2.5
    assert res[0]["source"]["id"]


def test_discover_dedupes_and_ignores_flat(db):
    seed(db)
    seed(db, name="flat topic", values=(5, 5, 5, 5, 5, 5, 5))
    seed(db, name="rust language", values=(10, 11, 10, 12, 11, 10, 55), provider="hn")
    d = discover(db, "30d")
    names = [i["topic"] for i in d["items"]]
    assert "flat topic" not in names
    assert len(names) == 1 and d["items"][0]["also_seen_as"]
