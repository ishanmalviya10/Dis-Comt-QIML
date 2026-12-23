"""10-day VaR backtest on NON-overlapping windows (optional, recommended; Table 19).

Calibrate on the first 70% of the HSI sample (as in the paper), then forecast the
10-day VaR at 95% and 99% and compare with realised 10-day losses on consecutive,
non-overlapping 10-day blocks of the held-out 30%. Unlike the one-year windows,
these blocks are close to independent, so the Kupiec and Christoffersen tests
have real power (about 170 blocks).

Historical simulation and Gaussian VaR run without your code. For RQMC and
classical MC fill hooks.simulate_horizon_losses; they are skipped otherwise.
Input : inputs/hsi.csv (Date, Close or Adj Close)
Output: results/var_10day.csv
Run   : python exp_var_10day.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import norm
from common import kupiec, christoffersen
import hooks

H = 10
EMBARGO = 252
HERE = os.path.dirname(os.path.abspath(__file__))
px = pd.read_csv(os.path.join(HERE, "inputs", "hsi.csv"), parse_dates=["Date"]).sort_values("Date")
col = "Adj Close" if "Adj Close" in px.columns else "Close"
logr = np.log(px[col].astype(float)).diff().dropna().values
split = int(0.7 * len(logr))
calib, test = logr[:split], logr[split + EMBARGO:]
nb = len(test) // H
real_loss = np.array([-(np.exp(test[i * H:(i + 1) * H].sum()) - 1) for i in range(nb)])

def var_hist(alpha):
    sums = np.array([calib[i:i + H].sum() for i in range(len(calib) - H + 1)])
    return np.quantile(-(np.exp(sums) - 1), alpha)

def var_gauss(alpha):
    mu, sd = calib.mean() * H, calib.std(ddof=1) * np.sqrt(H)
    return -(np.exp(mu + sd * norm.ppf(1 - alpha)) - 1)

methods = {"Historical simulation": var_hist, "Gaussian parametric": var_gauss}
for m, n in [("RQMC", 5000), ("MC", 10000)]:
    try:
        losses = hooks.simulate_horizon_losses(m, calib, H, n, seed=0)
        methods[m] = (lambda L: (lambda a: np.quantile(L, a)))(np.asarray(losses))
    except NotImplementedError:
        print(f"skipping {m}: fill hooks.simulate_horizon_losses")

rows = []
for name, f in methods.items():
    for alpha in (0.95, 0.99):
        v = f(alpha)
        br = (real_loss > v).astype(int)
        x, n, lr_uc, p_uc = kupiec(br, alpha)
        lr_ind, p_ind = christoffersen(br)
        rows.append(dict(method=name, alpha=alpha, var_10d=v, breaches=x, blocks=n,
                         breach_rate=x / n, kupiec_lr=lr_uc, kupiec_p=p_uc,
                         christoffersen_lr=lr_ind, christoffersen_p=p_ind))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(HERE, "results", "var_10day.csv"), index=False)
print(out.round(4).to_string(index=False))
