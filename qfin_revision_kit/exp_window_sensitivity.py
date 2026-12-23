"""Training-window sensitivity (Table 21). Requires hooks.run_t1, hooks.load_t3_panel
and hooks.fit_t3_weights.

T1: macro-F1 at h = 5 with the expanding window capped at 1, 3 and 5 years.
T3: out-of-sample Sharpe with a 1, 3 (paper) and 5-year lookback. The number of
    folds changes with the lookback; the 3-year row should reproduce Table 16.
Output: results/window_sensitivity.csv
Run   : python exp_window_sensitivity.py
"""
import os
import pandas as pd
from common import t3_folds, run_portfolio, portfolio_metrics
import hooks

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOWS = {"1 year": 252, "3 years": 756, "5 years": 1260}
rows = []
panel = hooks.load_t3_panel()
for name, days in WINDOWS.items():
    r = dict(window=name)
    r["QSVM_T1_macroF1"] = hooks.run_t1("QSVM", days)
    r["best_classical_T1_macroF1"] = max(hooks.run_t1(m, days) for m in ["XGBoost", "RandomForest", "RBF-SVM"])
    folds = t3_folds(len(panel), lookback=days)
    for alg in ["QA", "MV"]:
        ws = [hooks.fit_t3_weights(alg, panel.iloc[a:b], seed=i) for i, (a, b, c) in enumerate(folds)]
        fr, to = run_portfolio(panel.values, ws, folds)
        r[f"{alg}_T3_sharpe"] = portfolio_metrics(fr, to)[0]["sharpe_mean_of_folds"]
    r["T3_folds"] = len(folds)
    rows.append(r)
    print(r)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(HERE, "results", "window_sensitivity.csv"), index=False)
