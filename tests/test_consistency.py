from app.api.routers.v2 import _words
from app.services.trends_query import credible_growth


def test_related_requires_shared_word():
    assert _words("Amazon Ergo keyboard") & _words("ergo chair review")
    assert not (_words("Amazon Ergo") & _words("NSA advisory cronjob question"))


def test_credible_growth_raw_series():
    assert not credible_growth([0.01, 0.01, 0.02, 100, 100])   # tiny baseline vs peak
    assert not credible_growth([5, 50])                          # too short
    assert credible_growth([40, 45, 50, 80, 100])


def test_score_persistence_separates_one_off_from_sustained():
    from app.services.scoring import topic_score
    assert topic_score([1.0], 1, 7) == 90.0
    assert topic_score([1.0], 1, 1) < topic_score([1.0], 1, 4) < topic_score([1.0], 1, 7)
    assert topic_score([1.0, 1.0], 2, 1) > topic_score([1.0], 1, 7) - 25  # corroboration still counts


def test_compare_dedupes_keywords_case_insensitively(db):
    from app.services import trends_query as tq
    out = tq.compare(db, ["Zig", "zig", "Rust"], "30d")
    assert out["missing"] == ["Zig", "Rust"]


def test_cluster_titles_matches_bruteforce():
    from app.services.news_utils import cluster_titles, tokens, similar
    titles = ["Nvidia CEO testifies before Senate", "Senate hears Nvidia CEO testify", "Bitcoin plunges", "Bitcoin plunge hits crypto",
              "Apple reveals top podcasts", "", "Nvidia CEO testifies before Senate banking committee"]
    toks = [tokens(t) for t in titles]
    parent = list(range(len(titles)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i in range(len(titles)):
        for j in range(i):
            if similar(toks[i], toks[j], 0.6):
                parent[find(i)] = find(j)
    roots = {}
    expected = [roots.setdefault(find(i), len(roots)) for i in range(len(titles))]
    assert cluster_titles(titles, 0.6) == expected


def test_long_keyword_news_falls_back_to_distinctive_words(db, monkeypatch):
    from app.api.routers import v2
    arts = [{"id": 1, "title": "Nvidia chips smuggled to Iran, report says"}, {"id": 2, "title": "Nvidia earnings beat"},
            {"id": 3, "title": "Iran talks resume"}]

    def fake(db_, q=None, **k):
        return [a for a in arts if q and q.lower() in a["title"].lower()]

    monkeypatch.setattr(v2.news_svc, "list_news", fake)
    got = v2._news_by_words(db, "Nvidia chips linked to Iran satellite")
    assert [a["id"] for a in got] == [1]          # needs 2 distinctive words, not just "nvidia" or "iran"
    assert v2._related(db, "Nvidia chips linked to Iran satellite")["news"][0]["id"] == 1


def test_merge_similar_folds_cross_platform_duplicates():
    from app.services.trends_query import merge_similar
    mk = lambda t, s, p: {"topic": t, "slug": t.lower().replace(" ", "-"), "score": s, "providers": p, "points": 1}  # noqa: E731
    items = [mk("NSA advises immediate transition to post-quantum cryptography", 66.86, ["hackernews"]),
             mk("NSA Advises Immediate Transition to Post-Quantum Cryptography", 60.0, ["lobsters"]),
             mk("Bitcoin plunges", 50.0, ["bluesky"])]
    out = merge_similar(items)
    assert len(out) == 2
    nsa = next(i for i in out if i["topic"].lower().startswith("nsa"))
    assert nsa["providers"] == ["hackernews", "lobsters"] and nsa["score"] > 66.86
    assert nsa["also_seen_as"] == ["NSA Advises Immediate Transition to Post-Quantum Cryptography"]
    assert merge_similar(items[:1]) == items[:1]


def test_merge_similar_keeps_items_that_differ_by_number():
    from app.services.trends_query import merge_similar
    mk = lambda t: {"topic": t, "slug": t, "score": 50.0, "providers": ["producthunt"], "points": 1}  # noqa: E731
    assert len(merge_similar([mk("Launch 1"), mk("Launch 2"), mk("Launch 3")])) == 3
