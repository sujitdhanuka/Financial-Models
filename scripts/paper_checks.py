"""Extra checks reported in paper/paper.pdf: 99% VaR, violation clustering, Merton sensitivity."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from finmodels.merton import default_point, solve_merton
from finmodels.var import METHODS, christoffersen_test, kupiec_test, rolling_var

ROOT = Path(__file__).resolve().parents[1]
RISK_FREE = 0.03699

returns = np.log(pd.read_csv(ROOT / "data/nifty50.csv", index_col=0)["Close"]).diff().dropna()
out = {"returns": len(returns), "var": [], "merton": []}
for alpha in (0.05, 0.01):
    for name, fn in METHODS.items():
        kw = {"n_sims": 2000} if name == "monte_carlo" else {}
        var = rolling_var(returns, fn, alpha=alpha, **kw)
        r = returns.loc[var.index]
        hits = (r < -var).to_numpy()
        out["var"].append({
            "alpha": alpha, "method": name, "days": len(hits), "violations": int(hits.sum()),
            "rate": round(hits.mean(), 4),
            "rate_after_violation": round(hits[1:][hits[:-1]].mean(), 4),
            "kupiec_p": float(f"{kupiec_test(int(hits.sum()), len(hits), alpha)[1]:.4g}"),
            "independence_p": float(f"{christoffersen_test(hits)[1]:.4g}")})

for f in pd.read_csv(ROOT / "data/merton_inputs.csv").itertuples():
    k, e = default_point(f.short_term_cr, f.long_term_cr), f.price * f.shares / 1e7
    for case, (em, vm) in {"base": (1, 1), "equity_vol_x1.5": (1, 1.5), "equity_x2": (2, 1)}.items():
        m = solve_merton(e * em, f.equity_vol * vm, k, RISK_FREE)
        out["merton"].append({"firm": f.firm, "case": case, "asset_vol": round(m.asset_vol, 4),
                              "leverage": round(k / m.asset_value, 4),
                              "distance_to_default": round(m.distance_to_default, 2),
                              "default_probability": float(f"{m.default_probability:.3g}")})
(ROOT / "results/paper_checks.json").write_text(json.dumps(out, indent=1) + "\n")
print(pd.DataFrame(out["var"]).to_string(index=False))
print(pd.DataFrame(out["merton"]).to_string(index=False))
