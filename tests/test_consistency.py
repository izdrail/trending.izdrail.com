from app.api.routers.v2 import _words
from app.services.trends_query import credible_growth


def test_related_requires_shared_word():
    assert _words("Amazon Ergo keyboard") & _words("ergo chair review")
    assert not (_words("Amazon Ergo") & _words("NSA advisory cronjob question"))


def test_credible_growth_raw_series():
    assert not credible_growth([0.01, 0.01, 0.02, 100, 100])   # tiny baseline vs peak
    assert not credible_growth([5, 50])                          # too short
    assert credible_growth([40, 45, 50, 80, 100])
