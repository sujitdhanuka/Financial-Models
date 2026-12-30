import numpy as np
import pandas as pd
import pytest

from finmodels.garch import fit_garch, rolling_garch_var


def simulate(n, omega=2e-6, alpha=0.1, beta=0.88, nu=6, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_t(nu, n) * np.sqrt((nu - 2) / nu)
    r, var = np.empty(n), omega / (1 - alpha - beta)
    for i in range(n):
        r[i] = np.sqrt(var) * z[i]
        var = omega + alpha * r[i] ** 2 + beta * var
    return pd.Series(r)


def test_fit_recovers_known_parameters():
    m = fit_garch(simulate(20_000))
    assert m.alpha == pytest.approx(0.1, abs=0.02)
    assert m.beta == pytest.approx(0.88, abs=0.02)
    assert m.nu == pytest.approx(6, abs=1)


def test_t_fits_fat_tails_better_than_normal():
    r = simulate(5_000)
    assert fit_garch(r, "t").loglik > fit_garch(r, "normal").loglik + 50


def test_variance_matches_the_formula():
    r = simulate(500)
    m = fit_garch(r)
    v = m.variance(r)
    assert len(v) == 501
    assert v[1:] == pytest.approx(m.omega + m.alpha * (r - m.mu) ** 2 + m.beta * v[:-1])


def test_rolling_var_has_no_lookahead():
    r = simulate(700)
    shocked = r.copy()
    shocked.iloc[630] = -0.5
    a, b = (rolling_garch_var(x, window=500) for x in (r, shocked))
    assert a.loc[:630].equals(b.loc[:630])
    assert b.loc[631, 0.05] > 2 * a.loc[631, 0.05]


def test_violation_rate_is_right_on_simulated_data():
    r = simulate(4_000, seed=2)
    var = rolling_garch_var(r, tails=(0.05, 0.01))
    rates = (-var).gt(r.loc[var.index], axis=0).mean()
    assert rates[0.05] == pytest.approx(0.05, abs=0.012)
    assert rates[0.01] == pytest.approx(0.01, abs=0.006)


def test_bad_inputs():
    with pytest.raises(ValueError):
        fit_garch(simulate(100), "cauchy")
    with pytest.raises(ValueError):
        rolling_garch_var(simulate(100), window=100)
