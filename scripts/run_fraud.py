"""Train and test fraud models on data/creditcard.csv (see README for the download)."""
import argparse
from pathlib import Path

import pandas as pd

from finmodels.fraud import evaluate, models, time_split

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=ROOT / "data/creditcard.csv")
args = ap.parse_args()

splits = time_split(pd.read_csv(args.csv))
out = pd.DataFrame([{"model": n, **evaluate(m, *splits)} for n, m in models().items()]).round(4)
out.to_csv(ROOT / "results/fraud.csv", index=False)
print(out.to_string(index=False))
