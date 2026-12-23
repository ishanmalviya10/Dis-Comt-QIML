"""QAOA depth sweep on T2 (Table 15). Requires hooks.run_t2_qaoa.

Runs p = 1..P_MAX with everything else as in the paper and records the mean
highest regime probability, silhouette, ARI, persistence, transitions and run time.
The p = 3 row should reproduce Table 14 (silhouette 0.1735, ARI 0.1690,
persistence 0.5372, mean highest probability 0.412); if it does not, stop and
check the hook before using the other rows.
Run time grows quickly with p (about 1,100 s at p = 3). Start with P_MAX = 5.
Output: results/t2_depth_sweep.csv
Run   : python exp_t2_depth_sweep.py
"""
import os, time
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, adjusted_rand_score
import hooks

P_MAX = 6
SEED = 0
HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for p in range(1, P_MAX + 1):
    t0 = time.perf_counter()
    df = hooks.run_t2_qaoa(p, SEED)
    secs = df.attrs.get("seconds", time.perf_counter() - t0)
    probs = df[[c for c in df.columns if c.startswith("prob_")]].values
    labels = probs.argmax(1)
    X = df[["v_ret", "v_vol"]].values
    rows.append(dict(
        p=p,
        mean_highest_prob=probs.max(1).mean(),
        max_highest_prob=probs.max(1).max(),
        silhouette=silhouette_score(X, labels) if len(set(labels)) > 1 else np.nan,
        ari=adjusted_rand_score(df["ref_label"].values, labels),
        persistence=np.mean(labels[1:] == labels[:-1]),
        transitions=int(np.sum(labels[1:] != labels[:-1])),
        seconds=secs))
    print(rows[-1])
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "results", "t2_depth_sweep.csv"), index=False)
