"""Merton / KMV structural credit model.

Equity is a call option on firm assets V struck at the default point K:

    E         = V N(d1) - K exp(-rT) N(d2)
    sigma_E E = N(d1) sigma_V V

V and sigma_V are unobserved, so the two equations are solved jointly.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import root
from scipy.stats import norm


@dataclass(frozen=True)
class MertonResult:
    asset_value: float
    asset_vol: float
    distance_to_default: float      # d2, risk-neutral drift
    kmv_distance_to_default: float  # (V - K) / (V sigma_V)
    default_probability: float      # N(-d2), risk-neutral


def _d1_d2(v, sigma_v, k, r, t):
    s = sigma_v * np.sqrt(t)
    d1 = (np.log(v / k) + (r + 0.5 * sigma_v**2) * t) / s
    return d1, d1 - s


def equity_value(v, sigma_v, k, r, t=1.0):
    """Equity value and equity volatility implied by asset value and volatility."""
    d1, d2 = _d1_d2(v, sigma_v, k, r, t)
    e = v * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2)
    return e, norm.cdf(d1) * sigma_v * v / e


def default_point(short_term_liabilities, long_term_liabilities):
    """KMV convention: all short-term debt plus half of long-term debt."""
    return short_term_liabilities + 0.5 * long_term_liabilities


def solve_merton(equity, equity_vol, default_point, r, t=1.0):
    """Back out asset value and volatility. Money inputs must share one unit."""
    if min(equity, equity_vol, default_point, t) <= 0:
        raise ValueError("equity, equity_vol, default_point and t must be positive")

    def residuals(x):
        v, sigma_v = np.exp(x)  # log space keeps both positive
        e, s = equity_value(v, sigma_v, default_point, r, t)
        return [e / equity - 1, s / equity_vol - 1]

    v0 = equity + default_point * np.exp(-r * t)
    sol = root(residuals, np.log([v0, equity_vol * equity / v0]))
    if not sol.success or np.max(np.abs(sol.fun)) > 1e-6:
        raise RuntimeError(f"Merton solver did not converge: {sol.message}")

    v, sigma_v = np.exp(sol.x)
    _, d2 = _d1_d2(v, sigma_v, default_point, r, t)
    return MertonResult(v, sigma_v, d2, (v - default_point) / (v * sigma_v), norm.cdf(-d2))
