"""Shared helpers for the QFin revision experiments.

Conventions follow the manuscript:
  * T3: 756-day lookback, 63-day holding period, 49 folds from 29 Oct 2010,
    10 bp round-trip transaction cost charged on turnover.
  * Sharpe ratios are annualised with 252 trading days and r_f = 0.03.
  * Paired moving-block bootstrap, B = 1,000 (block = 4 folds for T3,
    21 trading days for T1), Holm-Bonferroni across a family of tests.
Change the constants below only if your original code used different values.
"""
import numpy as np
import pandas as pd

ANN = 252
RF = 0.03
LOOKBACK = 756
HOLD = 63
COST_ROUND_TRIP = 0.0010   # 10 bp round trip -> 5 bp per unit traded each way
B_BOOT = 1000
SEED = 12345


# ----------------------------------------------------------------------------- folds
def t3_folds(n_days, lookback=LOOKBACK, hold=HOLD):
    """Return a list of (train_start, test_start, test_end) index triples.
    With 3,852 aligned days this gives the 49 folds used in the paper."""
    starts = range(lookback, n_days - hold + 1, hold)
    return [(s - lookback, s, s + hold) for s in starts]


# ----------------------------------------------------------------------------- portfolio evaluation
def run_portfolio(simple_returns, weights_per_fold, folds, cost_round_trip=COST_ROUND_TRIP):
    """Hold each fold's weights over its test period (weights drift with prices),
    charge costs on turnover at each rebalance, and return a list of per-fold
    daily net return arrays plus per-fold turnover."""
    R = np.asarray(simple_returns, dtype=float)
    prev_end = np.zeros(R.shape[1])
    fold_returns, turnovers = [], []
    for (tr0, te0, te1), w in zip(folds, weights_per_fold):
        w = np.asarray(w, dtype=float)
        turnover = np.abs(w - prev_end).sum()
        cost = 0.5 * cost_round_trip * turnover
        holdings = w.copy()
        daily = []
        for t in range(te0, te1):
            gross = holdings @ R[t]
            daily.append(gross)
            holdings = holdings * (1 + R[t])
            tot = holdings.sum()
            holdings = holdings / tot if tot != 0 else holdings
        daily = np.array(daily)
        daily[0] -= cost
        fold_returns.append(daily)
        turnovers.append(turnover)
        prev_end = holdings
    return fold_returns, np.array(turnovers)


def sharpe(r, rf=RF):
    r = np.asarray(r)
    sd = r.std(ddof=1)
    return np.nan if sd == 0 else (r.mean() - rf / ANN) / sd * np.sqrt(ANN)


def sortino(r, rf=RF):
    r = np.asarray(r)
    down = r[r < 0]
    dd = np.sqrt((down ** 2).sum() / len(r)) if len(down) else np.nan
    return (r.mean() - rf / ANN) / dd * np.sqrt(ANN) if dd else np.nan


def max_drawdown(r):
    wealth = np.cumprod(1 + np.asarray(r))
    peak = np.maximum.accumulate(wealth)
    return (wealth / peak - 1).min()


def portfolio_metrics(fold_returns, turnovers=None):
    """Both definitions are reported, because the paper's Table 16 appears to use
    per-fold averages for Sharpe, Sortino, MaxDD and Calmar. Use the columns that
    match how your original numbers were computed."""
    allr = np.concatenate(fold_returns)
    per_sh = np.array([sharpe(r) for r in fold_returns])
    per_so = np.array([sortino(r) for r in fold_returns])
    per_dd = np.array([max_drawdown(r) for r in fold_returns])
    ann_ret = allr.mean() * ANN
    per_calmar = np.array([(r.mean() * ANN) / abs(d) if d < 0 else np.nan for r, d in zip(fold_returns, per_dd)])
    out = {
        "sharpe_mean_of_folds": np.nanmean(per_sh),
        "sharpe_pooled": sharpe(allr),
        "return_ann": ann_ret,
        "vol_ann": allr.std(ddof=1) * np.sqrt(ANN),
        "sortino_mean_of_folds": np.nanmean(per_so),
        "sortino_pooled": sortino(allr),
        "maxdd_mean_of_folds": per_dd.mean(),
        "maxdd_pooled": max_drawdown(allr),
        "calmar_mean_of_folds": np.nanmean(per_calmar),
        "calmar_pooled": ann_ret / abs(max_drawdown(allr)),
        "per_fold_sharpe_sd": np.nanstd(per_sh, ddof=1),
    }
    if turnovers is not None:
        out["turnover_mean"] = float(np.mean(turnovers))
    return out, per_sh


# ----------------------------------------------------------------------------- inference
def block_bootstrap_indices(n, block, rng):
    """Moving-block bootstrap (Kunsch 1989): indices of one resample of length n."""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=nb)
    idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
    return idx


def paired_bootstrap(diff, block, B=B_BOOT, seed=SEED):
    """Two-sided p-value for H0: mean(diff) = 0 and a 95% percentile CI,
    using the centred moving-block bootstrap."""
    d = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    obs = d.mean()
    means = np.array([d[block_bootstrap_indices(len(d), block, rng)].mean() for _ in range(B)])
    p = np.mean(np.abs(means - obs) >= abs(obs))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return obs, p, lo, hi


def holm(pvals, alpha=0.05):
    """Return a list of booleans (True = survives) in the original order."""
    p = np.asarray(pvals)
    order = np.argsort(p)
    m = len(p)
    survive = np.zeros(m, dtype=bool)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (m - rank):
            survive[i] = True
        else:
            break
    return survive.tolist()


# ----------------------------------------------------------------------------- VaR backtests
def kupiec(breaches, alpha):
    """Kupiec (1995) unconditional coverage LR test. alpha = VaR level (e.g. 0.95)."""
    from scipy.stats import chi2
    b = np.asarray(breaches, dtype=int)
    n, x = len(b), b.sum()
    p = 1 - alpha
    ph = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = (n - x) * np.log(1 - ph) + (x * np.log(ph) if x > 0 else 0.0) if ph < 1 else 0.0
    lr = -2 * (ll0 - ll1)
    return x, n, lr, chi2.sf(lr, 1)


def christoffersen(breaches):
    """Christoffersen (1998) independence LR test."""
    from scipy.stats import chi2
    b = np.asarray(breaches, dtype=int)
    n00 = n01 = n10 = n11 = 0
    for a, c in zip(b[:-1], b[1:]):
        if a == 0 and c == 0: n00 += 1
        elif a == 0 and c == 1: n01 += 1
        elif a == 1 and c == 0: n10 += 1
        else: n11 += 1
    pi0 = n01 / (n00 + n01) if (n00 + n01) else 0
    pi1 = n11 / (n10 + n11) if (n10 + n11) else 0
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    def ll(p, k0, k1):
        return (k0 * np.log(1 - p) if p < 1 and k0 else 0) + (k1 * np.log(p) if p > 0 and k1 else 0)
    lr = -2 * (ll(pi, n00 + n10, n01 + n11) - ll(pi0, n00, n01) - ll(pi1, n10, n11))
    return lr, chi2.sf(lr, 1)
