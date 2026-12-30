"""GARCH(1,1) volatility and one-day Value at Risk, with normal or Student-t shocks.

    r[t] = mu + e[t],    var[t] = omega + alpha * e[t-1]**2 + beta * var[t-1]

Student-t shocks are scaled to unit variance, so `var` is the variance in both cases.
VaR is a positive loss fraction, as in `finmodels.var`.
"""
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln
from scipy.stats import norm, t


@dataclass(frozen=True)
class Garch:
    mu: float
    omega: float
    alpha: float
    beta: float
    nu: float          # degrees of freedom; infinity means normal shocks
    start: float       # variance on the first day
    loglik: float

    @property
    def persistence(self):
        return self.alpha + self.beta

    def variance(self, returns):
        """Variance for every day in `returns`, plus the forecast for the next day."""
        return _variance(np.asarray(returns, float) - self.mu, self.omega, self.alpha, self.beta, self.start)

    def quantile(self, tail):
        """Quantile of a unit-variance shock."""
        return norm.ppf(tail) if np.isinf(self.nu) else t.ppf(tail, self.nu) * np.sqrt((self.nu - 2) / self.nu)


def _variance(e, omega, alpha, beta, start):
    shocks = np.concatenate([[start], omega + alpha * e**2])
    return lfilter([1.0], [1.0, -beta], shocks)


def _loglik(e, var, nu):
    if np.isinf(nu):
        return -0.5 * np.sum(np.log(2 * np.pi * var) + e**2 / var)
    c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    return np.sum(c - 0.5 * np.log(var) - (nu + 1) / 2 * np.log1p(e**2 / (var * (nu - 2))))


def fit_garch(returns, dist="t") -> Garch:
    """Maximum likelihood fit. `dist` is "t" or "normal"."""
    if dist not in ("t", "normal"):
        raise ValueError("dist must be 't' or 'normal'")
    r = np.asarray(returns, float)
    scale = r.std()
    x = r / scale                       # unit variance keeps the optimiser stable

    def unpack(p):
        return (*p[:4], p[4] if dist == "t" else np.inf)

    def loss(p):
        mu, omega, alpha, beta, nu = unpack(p)
        if alpha + beta >= 0.9999:
            return 1e10
        e = x - mu
        return -_loglik(e, _variance(e, omega, alpha, beta, 1.0)[:-1], nu)

    bounds = [(-1, 1), (1e-6, 1), (0, 0.9998), (0, 0.9998)] + [(2.05, 200)] * (dist == "t")
    limit = {"type": "ineq", "fun": lambda p: 0.9998 - p[2] - p[3]}
    with warnings.catch_warnings():     # SLSQP warns when it clips a trial step back to the bounds
        warnings.filterwarnings("ignore", message="Values in x were outside bounds")
        fits = [minimize(loss, [x.mean(), 1 - a - b, a, b] + [8.0] * (dist == "t"),
                         method="SLSQP", bounds=bounds, constraints=limit)
                for a, b in ((0.08, 0.90), (0.15, 0.75))]
    fits = [f for f in fits if np.isfinite(f.fun) and f.fun < 1e9]
    if not fits:
        raise RuntimeError("GARCH fit did not converge")
    best = min(fits, key=lambda f: f.fun)
    mu, omega, alpha, beta, nu = unpack(best.x)
    return Garch(mu * scale, omega * scale**2, alpha, beta, nu, scale**2, -best.fun - len(r) * np.log(scale))


def rolling_garch_var(returns: pd.Series, tails=(0.05,), dist="t", window=1000, refit_every=50) -> pd.DataFrame:
    """One-day VaR for each tail probability, using only the days before each forecast.

    Parameters are refitted every `refit_every` days on the last `window` days.
    Between refits they stay fixed, and only the variance is updated each day.
    """
    r = returns.to_numpy()
    if len(r) <= window:
        raise ValueError("need more returns than the window")
    out = np.empty((len(r) - window, len(tails)))
    for i in range(window, len(r), refit_every):
        end = min(i + refit_every, len(r))
        model = fit_garch(r[i - window:i], dist)
        # variance[k] uses returns up to k - 1, so the last return is not needed
        sigma = np.sqrt(model.variance(r[i - window:end - 1])[window:])
        for j, tail in enumerate(tails):
            out[i - window:end - window, j] = -(model.mu + sigma * model.quantile(tail))
    return pd.DataFrame(out, index=returns.index[window:], columns=list(tails))
