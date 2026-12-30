"""Backtest four one-day VaR methods on NIFTY 50 (or any Yahoo ticker)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from finmodels.var import METHODS, christoffersen_test, kupiec_test, rolling_var

ROOT = Path(__file__).resolve().parents[1]


def load(ticker, csv):
    if csv:
        return pd.read_csv(csv, index_col=0, parse_dates=True)["Close"]
    import yfinance as yf
    px = yf.download(ticker, start="2007-01-01", end="2025-12-31", auto_adjust=True, progress=False)
    return px["Close"].squeeze().dropna()


ap = argparse.ArgumentParser()
ap.add_argument("--ticker", default="^NSEI")
ap.add_argument("--csv", help="use a local CSV with Date and Close instead of downloading")
ap.add_argument("--alpha", type=float, default=0.05)
args = ap.parse_args()

returns = np.log(load(args.ticker, args.csv)).diff().dropna()
rows, series = [], {}
for name, fn in METHODS.items():
    kw = {"n_sims": 2000} if name == "monte_carlo" else {}
    var = series[name] = rolling_var(returns, fn, alpha=args.alpha, **kw)
    hits = returns.loc[var.index] < -var
    rows.append({"method": name, "days": len(hits), "violations": int(hits.sum()),
                 "rate": hits.mean(), "kupiec_p": kupiec_test(int(hits.sum()), len(hits), args.alpha)[1],
                 "independence_p": christoffersen_test(hits)[1]})
out = pd.DataFrame(rows).round(4)
out.to_csv(ROOT / "results/var_backtest.csv", index=False)
print(out.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 4.5))
r = returns.loc[series["ewma"].index]
ax.plot(r.index, r * 100, color="#b8bcc4", lw=0.5, label="Daily return")
ax.plot(r.index, -series["historical"] * 100, color="#2a78d6", lw=1.4, label="Historical VaR")
ax.plot(r.index, -series["ewma"] * 100, color="#d9592c", lw=1, label="EWMA VaR")
ax.set(ylabel="%", title=f"{args.ticker}: one-day {1 - args.alpha:.0%} VaR, 250-day window")
ax.legend(frameon=False, ncol=3)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "results/var_backtest.png", dpi=130)
