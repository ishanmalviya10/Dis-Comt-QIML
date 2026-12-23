"""95% bootstrap confidence intervals for the raw differences in Table 12.

Needs only saved outputs of your original runs, not a rerun.
Inputs:
  inputs/t3_fold_sharpe.csv : columns fold, QSVM, QAOA, QA, RQMC
                              (the 49 per-fold Sharpe ratios behind Table 11)
  inputs/t1_predictions.csv : columns date, y_true, QSVM, QAOA, QA, RQMC
                              (h = 5; labels as strings or ints; ONE prediction per
                              distinct day - if a day was predicted by several folds,
                              keep the prediction of the most recent training fold)
Output: results/bootstrap_ci.csv
Run   : python exp_bootstrap_ci.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from common import paired_bootstrap, block_bootstrap_indices, B_BOOT, SEED

HERE = os.path.dirname(os.path.abspath(__file__))
rows = []

# ---- T3: QA minus best other (QAOA), block = 4 folds
f = os.path.join(HERE, "inputs", "t3_fold_sharpe.csv")
if os.path.exists(f):
    s = pd.read_csv(f)
    for other in ["QAOA", "QSVM", "RQMC"]:
        obs, p, lo, hi = paired_bootstrap(s["QA"] - s[other], block=4)
        rows.append(dict(task="T3", comparison=f"QA - {other}", diff=obs, p=p, ci_low=lo, ci_high=hi))

# ---- T1: macro-F1 difference QSVM minus others, block = 21 days
f = os.path.join(HERE, "inputs", "t1_predictions.csv")
if os.path.exists(f):
    d = pd.read_csv(f, parse_dates=["date"]).sort_values("date").drop_duplicates("date", keep="last")
    y = d["y_true"].astype(str).values
    rng = np.random.default_rng(SEED)
    for other in ["QAOA", "QA", "RQMC"]:
        a, b = d["QSVM"].astype(str).values, d[other].astype(str).values
        obs = f1_score(y, a, average="macro") - f1_score(y, b, average="macro")
        boots = []
        for _ in range(B_BOOT):
            i = block_bootstrap_indices(len(y), 21, rng)
            boots.append(f1_score(y[i], a[i], average="macro") - f1_score(y[i], b[i], average="macro"))
        boots = np.array(boots)
        p = np.mean(np.abs(boots - obs) >= abs(obs))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append(dict(task="T1", comparison=f"QSVM - {other}", diff=obs, p=p, ci_low=lo, ci_high=hi,
                         distinct_days=len(y)))

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(HERE, "results", "bootstrap_ci.csv"), index=False)
print(out.round(4).to_string(index=False))
