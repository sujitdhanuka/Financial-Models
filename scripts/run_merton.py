"""Solve the Merton model for the firms in data/merton_inputs.csv."""
from pathlib import Path

import pandas as pd

from finmodels.merton import default_point, solve_merton

ROOT = Path(__file__).resolve().parents[1]
RISK_FREE = 0.03699

rows = []
for f in pd.read_csv(ROOT / "data/merton_inputs.csv").itertuples():
    k = default_point(f.short_term_cr, f.long_term_cr)
    m = solve_merton(f.price * f.shares / 1e7, f.equity_vol, k, RISK_FREE)  # rupees -> crore
    rows.append({"firm": f.firm, "as_of": f.as_of, "equity_vol": f.equity_vol,
                 "asset_vol": m.asset_vol, "leverage_K/V": k / m.asset_value,
                 "distance_to_default": m.distance_to_default,
                 "default_probability": m.default_probability})
out = pd.DataFrame(rows).round(4)
out.to_csv(ROOT / "results/merton.csv", index=False)
print(out.to_string(index=False))
