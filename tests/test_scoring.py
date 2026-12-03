import math

from app.services import scoring as s


def test_growth_pct():
    assert s.growth_pct([10, 10, 20, 20]) == 100.0
    assert s.growth_pct([20, 20, 10, 10]) == -50.0
    assert s.growth_pct([5]) is None
    assert s.growth_pct([0, 0, 5, 5]) is None  # zero baseline: unknown, not infinite


def test_momentum_positive_when_accelerating():
    assert s.momentum([1, 1, 1, 2, 4, 8]) > 0
    assert s.momentum([8, 4, 2, 1, 1, 1]) < 0
    assert s.momentum([1, 2]) is None


def test_zscore_and_anomaly():
    z = s.zscore([10, 11, 9, 10, 10, 11, 40])
    assert z > 5 and s.is_anomaly(z)
    assert s.zscore([1, 2, 3]) is None
    assert s.zscore([5, 5, 5, 5, 5, 6]) is None  # flat baseline: no inf (JSON-unsafe, QA #26)
    assert not s.is_anomaly(None)


def test_topic_score_bounds_and_cross_platform_bonus():
    one = s.topic_score([1.0], 1)
    three = s.topic_score([1.0, 1.0, 1.0], 3)
    assert one == 90.0 and three > one and three <= 100
    assert s.topic_score([], 0) == 0.0
