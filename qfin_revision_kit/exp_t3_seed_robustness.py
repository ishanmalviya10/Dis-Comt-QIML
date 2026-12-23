"""Seed robustness of the T3 result (recommended, not yet in the paper).

Re-runs QA and the QAOA adapter (the closest competitor) with 10 different seeds.
If QA's mean Sharpe stays above QAOA's across seeds, this answers the obvious
follow-up question "was 0.93 a lucky seed?" before a reviewer asks it.
About 10 x 281 s for QA. Requires hooks.load_t3_panel and hooks.fit_t3_weights.
Output: results/t3_seed_robustness.csv
"""
import os
import numpy as np
import pandas as pd
from common import t3_folds, run_portfolio, portfolio_metrics
import hooks

SEEDS = range(10)
HERE = os.path.dirname(os.path.abspath(__file__))
panel = hooks.load_t3_panel()
folds = t3_folds(len(panel))
rows = []
for s in SEEDS:
    for alg in ["QA", "QAOA"]:
        ws = [hooks.fit_t3_weights(alg, panel.iloc[a:b], seed=1000 * s + i) for i, (a, b, c) in enumerate(folds)]
        fr, to = run_portfolio(panel.values, ws, folds)
        rows.append(dict(seed=s, algorithm=alg, sharpe=portfolio_metrics(fr, to)[0]["sharpe_mean_of_folds"]))
        print(rows[-1])
df = pd.DataFrame(rows)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
df.to_csv(os.path.join(HERE, "results", "t3_seed_robustness.csv"), index=False)
print(df.groupby("algorithm")["sharpe"].agg(["mean", "std", "min", "max"]).round(4))
