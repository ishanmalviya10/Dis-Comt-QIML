"""Compute-matched T3 comparison (Table 17). Requires hooks.load_t3_panel,
hooks.fit_t3_weights and hooks.t3_train_score.

Setting "matched_up"  : QA runs as in the paper; every other algorithm gets random
                        restarts (new seeds) until it has used the same wall-clock
                        time as QA on that fold; the restart with the best
                        in-sample score is kept.
Setting "matched_down": QA runs with fewer sweeps so that its total time is close to
                        the cheapest adapter (about 2 s over 49 folds in the paper).
                        Set QA_FAST_SWEEPS below; start with 5 and adjust.
Output: results/t3_matched_summary.csv, results/t3_matched_fold_sharpe.csv
Run   : python exp_t3_compute_matched.py      (roughly 20-30 min on one core)
"""
import os, time
import numpy as np
import pandas as pd
from common import t3_folds, run_portfolio, portfolio_metrics, paired_bootstrap, holm
import hooks

QA_SWEEPS = 600
QA_FAST_SWEEPS = 5
OTHERS = ["QAOA", "QSVM", "RQMC"]
HERE = os.path.dirname(os.path.abspath(__file__))

panel = hooks.load_t3_panel()
R = panel.values
folds = t3_folds(len(R))
assert len(folds) == 49, f"expected 49 folds, got {len(folds)}"

weights = {k: [] for k in ["QA"] + [f"{o}_up" for o in OTHERS] + ["QA_down"]}
times = {k: 0.0 for k in weights}
for fi, (a, b, c) in enumerate(folds):
    train = panel.iloc[a:b]
    t0 = time.perf_counter()
    weights["QA"].append(hooks.fit_t3_weights("QA", train, seed=fi, sweeps=QA_SWEEPS))
    budget = time.perf_counter() - t0
    times["QA"] += budget
    for o in OTHERS:
        t0, best, best_s, k = time.perf_counter(), None, -np.inf, 0
        while True:
            w = hooks.fit_t3_weights(o, train, seed=1000 * fi + k)
            s = hooks.t3_train_score(w, train)
            if s > best_s:
                best, best_s = w, s
            k += 1
            if time.perf_counter() - t0 >= budget:
                break
        weights[f"{o}_up"].append(best)
        times[f"{o}_up"] += time.perf_counter() - t0
    t0 = time.perf_counter()
    weights["QA_down"].append(hooks.fit_t3_weights("QA", train, seed=fi, sweeps=QA_FAST_SWEEPS))
    times["QA_down"] += time.perf_counter() - t0
    print(f"fold {fi + 1}/49 done, QA budget {budget:.2f}s")

sharpes, summary = {}, []
for k, ws in weights.items():
    fr, to = run_portfolio(R, ws, folds)
    m, per = portfolio_metrics(fr, to)
    sharpes[k] = per
    summary.append(dict(run=k, seconds_total=times[k], **m))
summary = pd.DataFrame(summary)

# tests: QA vs each up-matched adapter; QA_down vs original (non-matched) adapters
tests = []
for o in OTHERS:
    obs, p, lo, hi = paired_bootstrap(sharpes["QA"] - sharpes[f"{o}_up"], block=4)
    tests.append(dict(setting="all given QA time", comparison=f"QA vs {o}", diff=obs, p=p, ci_low=lo, ci_high=hi))
orig = {}
for o in OTHERS:   # original adapters at their own (short) run time
    fr, _ = run_portfolio(R, [hooks.fit_t3_weights(o, panel.iloc[a:b], seed=fi) for fi, (a, b, c) in enumerate(folds)], folds)
    orig[o] = portfolio_metrics(fr)[1]
    obs, p, lo, hi = paired_bootstrap(sharpes["QA_down"] - orig[o], block=4)
    tests.append(dict(setting="QA limited", comparison=f"QA vs {o}", diff=obs, p=p, ci_low=lo, ci_high=hi))
tests = pd.DataFrame(tests)
tests["holm_survives"] = None
for sname, g in tests.groupby("setting"):
    tests.loc[g.index, "holm_survives"] = holm(g["p"].values)

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
summary.to_csv(os.path.join(HERE, "results", "t3_matched_summary.csv"), index=False)
tests.to_csv(os.path.join(HERE, "results", "t3_matched_tests.csv"), index=False)
pd.DataFrame(sharpes).to_csv(os.path.join(HERE, "results", "t3_matched_fold_sharpe.csv"), index_label="fold")
print(summary[["run", "seconds_total", "sharpe_mean_of_folds"]].round(4).to_string(index=False))
print(tests.round(4).to_string(index=False))
