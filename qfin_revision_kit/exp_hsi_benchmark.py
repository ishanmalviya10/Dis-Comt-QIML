"""HSI buy-and-hold over the same 49 out-of-sample folds (Table 16, last row).

Needs only a price file, not your code.
Input : inputs/hsi.csv with columns Date and Close (or Adj Close).
        Optional inputs/t3_dates.csv with one column Date listing the 3,852 aligned
        trading days of the constituent panel (gives an exact match to the folds).
Output: results/hsi_benchmark.csv
Run   : python exp_hsi_benchmark.py
"""
import os
import numpy as np
import pandas as pd
from common import t3_folds, portfolio_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
px = pd.read_csv(os.path.join(HERE, "inputs", "hsi.csv"), parse_dates=["Date"]).sort_values("Date")
col = "Adj Close" if "Adj Close" in px.columns else "Close"
px = px.set_index("Date")[col].astype(float)

dates_file = os.path.join(HERE, "inputs", "t3_dates.csv")
if os.path.exists(dates_file):
    dates = pd.to_datetime(pd.read_csv(dates_file)["Date"])
    px = px.reindex(dates).ffill()
else:
    px = px[px.index >= "2010-10-29"].iloc[:3852]

ret = px.pct_change().fillna(0.0).values
folds = t3_folds(len(ret))
print(f"{len(ret)} days, {len(folds)} folds")
fold_returns = [ret[te0:te1] for (_, te0, te1) in folds]   # buy and hold, no costs
m, per_fold = portfolio_metrics(fold_returns)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
pd.DataFrame([m]).to_csv(os.path.join(HERE, "results", "hsi_benchmark.csv"), index=False)
pd.DataFrame({"fold": range(1, len(per_fold) + 1), "sharpe": per_fold}).to_csv(
    os.path.join(HERE, "results", "hsi_per_fold_sharpe.csv"), index=False)
for k, v in m.items():
    print(f"{k:24s} {v: .4f}")
