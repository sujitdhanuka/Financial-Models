"""One-day Value at Risk estimators and backtesting.

VaR is reported as a positive loss fraction. `alpha` is the tail probability,
so alpha=0.05 is 95% VaR.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm


def historical_var(returns, alpha=0.05):
    return -np.quantile(returns, alpha)


def parametric_var(returns, alpha=0.05):
    return -(np.mean(returns) + norm.ppf(alpha) * np.std(returns, ddof=1))


def ewma_var(returns, alpha=0.05, lam=0.94):
    """RiskMetrics: zero mean, exponentially weighted variance."""
    r = np.asarray(returns)
    w = lam ** np.arange(len(r) - 1, -1, -1)
    return -norm.ppf(alpha) * np.sqrt(np.sum(w * r**2) / w.sum())


def monte_carlo_var(returns, alpha=0.05, n_sims=10_000, seed=0):
    """Simulated normal log-returns; converges to parametric VaR by construction."""
    rng = np.random.default_rng(seed)
    return -np.quantile(rng.normal(np.mean(returns), np.std(returns, ddof=1), n_sims), alpha)


METHODS = {
    "historical": historical_var,
    "parametric": parametric_var,
    "ewma": ewma_var,
    "monte_carlo": monte_carlo_var,
}


def rolling_var(returns: pd.Series, method, window=250, **kwargs) -> pd.Series:
    """VaR for day t estimated only from the `window` days before t."""
    r = returns.to_numpy()
    out = [method(r[i - window:i], **kwargs) for i in range(window, len(r))]
    return pd.Series(out, index=returns.index[window:])


def kupiec_test(violations: int, n: int, alpha=0.05):
    """Kupiec proportion-of-failures test. H0: the violation rate equals alpha."""
    p = violations / n

    def loglik(q):
        a = (n - violations) * np.log(1 - q) if violations < n else 0.0
        b = violations * np.log(q) if violations > 0 else 0.0
        return a + b

    lr = max(0.0, 2 * (loglik(p) - loglik(alpha)))
    return lr, chi2.sf(lr, 1)


def christoffersen_test(hits):
    """Independence test. H0: a violation today does not depend on yesterday's."""
    h = np.asarray(hits, dtype=int)
    prev, cur = h[:-1], h[1:]
    n00, n01 = np.sum((prev == 0) & (cur == 0)), np.sum((prev == 0) & (cur == 1))
    n10, n11 = np.sum((prev == 1) & (cur == 0)), np.sum((prev == 1) & (cur == 1))

    def ll(stay, move):
        total = stay + move
        return sum(k * np.log(k / total) for k in (stay, move) if k > 0)

    lr = max(0.0, 2 * (ll(n00, n01) + ll(n10, n11) - ll(n00 + n10, n01 + n11)))
    return lr, chi2.sf(lr, 1)
