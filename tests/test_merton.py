import pytest

from finmodels.merton import default_point, equity_value, solve_merton


@pytest.mark.parametrize("v,s,k", [(150, 0.2, 100), (105, 0.05, 100), (300, 0.6, 100)])
def test_round_trip(v, s, k):
    e, se = equity_value(v, s, k, 0.05)
    m = solve_merton(e, se, k, 0.05)
    assert m.asset_value == pytest.approx(v, rel=1e-4)
    assert m.asset_vol == pytest.approx(s, rel=1e-3)


def test_more_debt_means_more_default_risk():
    pds = [solve_merton(100, 0.5, k, 0.04).default_probability for k in (50, 100, 300)]
    assert pds == sorted(pds)


def test_scale_invariant():
    a, b = solve_merton(100, 0.4, 80, 0.04), solve_merton(1e7, 0.4, 8e6, 0.04)
    assert a.default_probability == pytest.approx(b.default_probability, rel=1e-6)


def test_default_point_and_validation():
    assert default_point(10, 20) == 20
    with pytest.raises(ValueError):
        solve_merton(-1, 0.3, 10, 0.04)
