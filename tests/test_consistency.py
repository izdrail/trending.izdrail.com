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
