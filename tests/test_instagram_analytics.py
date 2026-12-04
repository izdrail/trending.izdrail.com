from datetime import datetime, timedelta

from app.services import instagram_analytics as a

T0 = datetime(2026, 12, 1)


def s(*vals, hours=24):
    return [(T0 + timedelta(hours=hours * i), v) for i, v in enumerate(vals)]


def test_growth_basic_unsorted_and_guards():
    g = a.growth(list(reversed(s(100, 150))))
    assert g["delta"] == 50 and g["pct"] == 50.0 and g["per_hour"] == 50 / 24 and g["metric_type"] == "derived"
    assert a.growth(s(100)) is None and a.growth([]) is None
    assert a.growth(s(0.2, 5))["pct"] is None  # tiny base: no inflated percentage
    assert a.growth(s(10, None, 20)) ["delta"] == 10  # missing values skipped


def test_duplicate_timestamp_last_wins():
    assert a.growth([(T0, 1), (T0 + timedelta(hours=1), 5), (T0 + timedelta(hours=1), 10)])["delta"] == 9


def test_acceleration():
    r = a.acceleration(s(0, 10, 40))
    assert r["velocity_prev"] == 10 / 24 and r["acceleration"] > 0
    assert a.acceleration(s(0, 10)) is None


def test_zscore_needs_history_and_spread():
    assert a.zscore(s(1, 2, 3, 4)) is None
    assert a.zscore(s(5, 5, 5, 5, 9)) is None  # flat history
    assert a.zscore(s(10, 12, 11, 13, 40))["z"] > 3


def test_momentum():
    assert a.momentum(s(1, 2, 3)) is None
    assert a.momentum(s(10, 10, 10, 20, 20, 20))["ratio"] == 2.0
    assert a.momentum(s(0, 0, 0, 5, 5, 5)) is None  # zero baseline


def test_rank_movement():
    assert a.rank_movement(s(10, 4))["moved_up"] == 6
    assert a.rank_movement(s(4)) is None


def test_emerging_needs_volume_and_lift():
    assert a.emerging_score(s(0, 0, 1)) is None
    assert a.emerging_score(s(0, 0, 1, 0)) is None  # recent total too small
    hot = a.emerging_score(s(0, 1, 6, 9))
    steady = a.emerging_score(s(8, 9, 8, 9))
    assert hot["score"] > 3 > abs(steady["score"]) and hot["metric_type"] == "derived"
