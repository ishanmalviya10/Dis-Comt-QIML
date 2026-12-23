"""Connect the experiments to YOUR existing QFin code.

Fill in each function by calling the code that produced the original results.
Do not re-implement the algorithms here: the new numbers must come from the
same code, settings and seeds as the published tables, otherwise they are not
comparable. Every function documents exactly what it must return.

Functions you need for each experiment:
  exp_t3_compute_matched.py  -> load_t3_panel, fit_t3_weights, t3_train_score
  exp_t3_seed_robustness.py  -> load_t3_panel, fit_t3_weights
  exp_t2_depth_sweep.py      -> run_t2_qaoa
  exp_window_sensitivity.py  -> load_t3_panel, fit_t3_weights, run_t1
  exp_var_10day.py           -> simulate_horizon_losses
"""
import os
import sys
import numpy as np
import pandas as pd
from config import PROJECT_PATH

# Make your QFin project importable from this separate folder.
if not PROJECT_PATH or not os.path.isdir(PROJECT_PATH):
    raise SystemExit("Set PROJECT_PATH in config.py to your QFin project folder first.")
sys.path.insert(0, PROJECT_PATH)
os.chdir(PROJECT_PATH)  # so relative data paths in your code still work

# Import your own modules below, for example:
# from qfin.portfolio import solve_t3_sqa


def load_t3_panel():
    """Return a DataFrame of DAILY SIMPLE returns for the 11 constituents,
    indexed by date, 3,852 rows starting 29 Oct 2010 (same alignment as the paper).
    Columns = tickers. Prices must be adjusted for splits and dividends."""
    raise NotImplementedError("Load the 11-stock return panel used in the paper.")


def fit_t3_weights(algorithm, train_returns, seed, sweeps=None):
    """Return a 1-D numpy array of portfolio weights (sum to 1, long-only) for one fold.

    algorithm     : one of "QA", "QAOA", "QSVM", "RQMC", "MV", "RP", "EW"
    train_returns : DataFrame of the 756-day lookback window (daily simple returns)
    seed          : integer random seed; different seeds must give different restarts
    sweeps        : only used for "QA"; number of SQA sweeps (default in the paper: 600)

    Use exactly the adapters of Table 5 and the settings of Table 6
    (kappa = 6, w_max = 0.20, P = 10 replicas, Gamma 3.0 -> 0.05, ...)."""
    raise NotImplementedError


def t3_train_score(weights, train_returns):
    """In-sample score used to pick the best of several restarts (higher = better).
    Default: the mean-variance utility mu'w - q w'Sigma w of Eq. (15) without penalties.
    Set Q_RISK to the q used in your code."""
    Q_RISK = 1.0  # <-- replace with your q
    mu = train_returns.mean().values * 252
    sig = train_returns.cov().values * 252
    return float(mu @ weights - Q_RISK * weights @ sig @ weights)


def run_t2_qaoa(p, seed):
    """Run the T2 QAOA regime experiment exactly as in the paper but with depth p.
    Return a DataFrame with one row per 21-day regime window and columns:
        start, end           : window dates
        prob_0 .. prob_{K-1} : soft regime probabilities (rows sum to 1)
        v_ret, v_vol         : the standardised state vector used for silhouette
        ref_label            : reference label used for the ARI in the paper
                               (from the seven dated stress windows, Table 7)
    and an attribute df.attrs["seconds"] with the wall-clock run time."""
    raise NotImplementedError


def run_t1(model, max_train_days):
    """Run the T1 walk-forward experiment at h = 5 for `model`
    ("QSVM", "XGBoost", "RandomForest", "RBF-SVM"), with the expanding training
    window capped at `max_train_days` (None = uncapped, as in the paper).
    Return the macro-F1 over all out-of-sample predictions (as in Table 13)."""
    raise NotImplementedError


def simulate_horizon_losses(method, calib_log_returns, horizon_days, n_paths, seed):
    """Return a 1-D array of simulated portfolio losses L = -(V_T - V_0)/V_0 over
    `horizon_days`, from the simulator calibrated on `calib_log_returns`.
    method: "RQMC" or "MC" (Student-t GBM, as in Section 4.4)."""
    raise NotImplementedError
