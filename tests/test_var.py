import numpy as np
import pandas as pd
import pytest

from finmodels.var import METHODS, christoffersen_test, historical_var, kupiec_test, rolling_var


@pytest.mark.parametrize("name", METHODS)
def test_normal_returns_give_textbook_var(name):
    r = np.random.default_rng(1).normal(0, 0.01, 20_000)
    tol = 0.2 if name == "ewma" else 0.05  # EWMA uses a short effective sample
    assert METHODS[name](r) == pytest.approx(0.01645, rel=tol)


def test_rolling_var_has_no_lookahead():
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300))
    shocked = r.copy()
    shocked.iloc[280] = -0.5
    a, b = rolling_var(r, historical_var), rolling_var(shocked, historical_var)
    assert a.loc[:280].equals(b.loc[:280])


def test_kupiec():
    assert kupiec_test(50, 1000)[1] == pytest.approx(1)
    assert kupiec_test(100, 1000)[1] < 0.001
    assert 0 <= kupiec_test(0, 100)[1] < 0.05


def test_christoffersen_detects_clusters():
    assert christoffersen_test([0] * 90 + [1] * 10)[1] < 0.001
    assert christoffersen_test(np.random.default_rng(3).random(2000) < 0.05)[1] > 0.01
