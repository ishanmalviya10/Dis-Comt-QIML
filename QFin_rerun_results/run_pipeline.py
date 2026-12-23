# %% cell 0 (code)
# =============================================================================
# QFin -- COMPLETE SINGLE-FILE PIPELINE (all parts, patch already applied)
#
# Quantum-inspired Financial INtelligence: four task-aligned pillars
#   P1 QSVM -> T1 Trend      P2 QAOA -> T2 Regime
#   P3 QA   -> T3 Allocation P4 QMC  -> T4 Risk
#
# CELL ORDER MATTERS. The patch (CELL 11B) must run AFTER CELL 11, because it
# OVERRIDES qaoa_block_solve() and cell_QAOA_T1() and REBUILDS the asset panel.
# Running it earlier raises NameError: CFG is not defined.
#
#   CELL 0        install, then Runtime > Restart session
#   CELL 1  - 9   config, data, features, pillars          (Part 1)
#   CELL 10 - 11  shared inputs + the 16 matrix cells      (Part 2)
#   CELL 11B      PATCH  <-- performance + asset universe
#   CELL 12 - 17  run matrix, TAS, baselines, CSV export   (Part 2)
#   CELL 18 - 26  all figures                              (Part 3)
# =============================================================================


# =============================================================================
# QFin : Quantum-inspired Financial INtelligence, four task-aligned pillars
# PART 1 of 2 : setup, data, features, and the four pillars (P1-P4)
#
# Google Colab. Each "# %% [CELL n]" block is one notebook cell.
# Runtime: CPU is sufficient. Total wall clock for Part 1 ~= 12-20 minutes.
# =============================================================================


# %% [CELL 0] -----------------------------------------------------------------
# INSTALL. Run once per Colab session, then Runtime > Restart session.
# Pinned versions that are known to co-install cleanly on Colab (Python 3.11).

# [removed pip install]
# [removed]                 "seaborn==0.13.2" "arch==7.2.0"
print("Install complete. Now: Runtime > Restart session, then run CELL 1 onward.")


# %% [CELL 1] -----------------------------------------------------------------
# IMPORTS AND GLOBAL CONFIG

import os, json, time, warnings, itertools
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import stats
from scipy.stats import qmc
from scipy.optimize import minimize

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (f1_score, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, matthews_corrcoef,
                             confusion_matrix, silhouette_score,
                             calinski_harabasz_score, davies_bouldin_score,
                             adjusted_rand_score)
import xgboost as xgb

warnings.filterwarnings("ignore")

SEED = 20260728
rng_global = np.random.default_rng(SEED)
np.random.seed(SEED)

OUT = os.environ.get("QFIN_OUT","/home/claude/qfin/rerun/qfin4_out")
os.makedirs(OUT, exist_ok=True)
os.makedirs(f"{OUT}/tables", exist_ok=True)
os.makedirs(f"{OUT}/figs", exist_ok=True)
os.makedirs(f"{OUT}/artifacts", exist_ok=True)

CFG = dict(
    # ---- data ----
    index_ticker   = "^HSI",
    start          = "2000-01-03",
    end            = "2026-06-30",
    constituents   = ["0005.HK","0700.HK","1299.HK","0939.HK","3988.HK",
                      "2318.HK","3690.HK","1810.HK","0941.HK","0883.HK",
                      "0388.HK","0016.HK","1113.HK","0002.HK","0011.HK"],
    # ---- T1 trend ----
    horizons       = [3, 5, 10],
    label_band_k   = 0.5,          # tau = k * sigma21 * sqrt(h)
    qsvm_D         = 256,          # random Fourier features
    qsvm_C         = 1.0,
    qsvm_gamma     = 0.05,
    # ---- T2 regime ----
    n_regimes      = 3,
    regime_window  = 21,           # days per regime observation
    qaoa_block     = 6,            # windows per QAOA block -> n_q = block*K
    qaoa_p         = 3,
    qaoa_shots     = 2048,
    qaoa_maxiter   = 120,
    lam_onehot     = 8.0,
    lam_smooth     = 2.0,
    # ---- T3 allocation ----
    cardinality    = 8,
    bits_per_w     = 3,
    w_min          = 0.02,
    w_max          = 0.20,
    risk_aversion  = 1.0,
    sqa_replicas   = 20,
    sqa_sweeps     = 2000,
    sqa_gamma0     = 3.0,
    sqa_gammaT     = 0.05,
    sqa_T          = 0.05,
    lookback_days  = 756,
    hold_days      = 63,
    tcost_bps      = 10.0,
    rf_annual      = 0.03,
    # ---- T4 risk ----
    mc_paths       = 5000,
    mc_horizon     = 252,
    alphas         = [0.95, 0.99],
    student_nu     = 5,
    # ---- validation ----
    test_window    = 252,
    step           = 63,
    embargo        = 5,
    n_bootstrap    = 1000,
    block_len      = 21,
)
TRADING_DAYS = 252

with open(f"{OUT}/artifacts/config.json", "w") as f:
    json.dump({k: (v if not isinstance(v, np.ndarray) else v.tolist())
               for k, v in CFG.items()}, f, indent=2)
print("Config saved. Seed =", SEED)


# %% [CELL 2] -----------------------------------------------------------------
# DATA INGESTION  (Layer 0)


DATA_IDX = os.environ.get("QFIN_IDX")      # saved Yahoo index file (original run)
DATA_PX  = os.environ.get("QFIN_PX")       # Yahoo prices, long format
idx = pd.read_csv(DATA_IDX, parse_dates=["Date"], index_col="Date")
idx = idx[["Open","High","Low","Close","Adj Close","Volume"]].copy()
idx = idx[~idx.index.duplicated(keep="first")].sort_index()
idx = idx.ffill(limit=1).dropna(subset=["Close"])
print(f"  ^HSI: {len(idx)} rows, {idx.index.min().date()} -> {idx.index.max().date()}")
_long = pd.read_csv(DATA_PX, parse_dates=["Date"])
px = {}
for t in CFG["constituents"]:
    d = _long[_long.Ticker == t].set_index("Date").sort_index()
    d = d[(d.index >= CFG["start"]) & (d.index < CFG["end"])]
    if len(d) == 0:
        print(f"  {t}: FAILED (no data)"); continue
    s_ = d["AdjClose"].astype(float)
    s_ = s_[~s_.index.duplicated(keep="first")]
    if s_.notna().mean() > 0.80:
        px[t] = s_; print(f"  {t}: ok ({s_.notna().sum()} obs)")
    else:
        print(f"  {t}: SKIPPED (too sparse)")
prices = pd.DataFrame(px).reindex(idx.index).ffill(limit=3)
prices = prices.dropna(axis=1, thresh=int(0.80*len(prices)))
prices = prices.dropna()
print(f"Constituent panel: {prices.shape[0]} days x {prices.shape[1]} assets")
idx.to_csv(f"{OUT}/artifacts/hsi_index_raw.csv")
prices.to_csv(f"{OUT}/artifacts/hsi_constituents.csv")

# %% [CELL 3] -----------------------------------------------------------------
# FEATURE & VOLATILITY ENGINEERING  (Layer 1) -> 42 features

def build_features(df):
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    X = pd.DataFrame(index=df.index)

    # --- Return block (7) ---
    X["ret"]     = c.pct_change()
    X["logret"]  = np.log(c / c.shift(1))
    for k in [1, 2, 3, 5, 10]:
        X[f"logret_lag{k}"] = X["logret"].shift(k)

    # --- Trend block (9), all as ratio-to-close for stationarity ---
    for w in [5, 10, 20, 50, 100, 200]:
        X[f"sma{w}_r"] = c.rolling(w).mean() / c - 1.0
    for w in [12, 26, 50]:
        X[f"ema{w}_r"] = c.ewm(span=w, adjust=False).mean() / c - 1.0

    # --- Momentum block (9) ---
    d  = c.diff()
    up = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    X["rsi14"] = 100 - 100 / (1 + up / (dn + 1e-12))
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig  = macd.ewm(span=9, adjust=False).mean()
    X["macd"]      = macd / c
    X["macd_sig"]  = sig / c
    X["macd_hist"] = (macd - sig) / c
    X["roc10"] = c.pct_change(10)
    lo14, hi14 = l.rolling(14).min(), h.rolling(14).max()
    X["stoch_k"] = 100 * (c - lo14) / (hi14 - lo14 + 1e-12)
    X["stoch_d"] = X["stoch_k"].rolling(3).mean()
    X["williams_r"] = -100 * (hi14 - c) / (hi14 - lo14 + 1e-12)
    tp = (h + l + c) / 3
    X["cci20"] = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).std() + 1e-12)

    # --- VOLATILITY block (12) : shared state variable for all four pillars ---
    for w in [5, 10, 21, 63]:
        X[f"rv{w}"] = X["logret"].rolling(w).std() * np.sqrt(TRADING_DAYS)
    X["parkinson"] = np.sqrt((np.log(h/l)**2).rolling(21).mean()/(4*np.log(2))) \
                     * np.sqrt(TRADING_DAYS)
    gk = 0.5*np.log(h/l)**2 - (2*np.log(2)-1)*np.log(c/o)**2
    X["garman_klass"] = np.sqrt(gk.rolling(21).mean().clip(lower=0)) * np.sqrt(TRADING_DAYS)
    X["ewma_vol"] = X["logret"].ewm(alpha=1-0.94, adjust=False).std() * np.sqrt(TRADING_DAYS)
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    X["bb_width"] = 4 * s20 / (m20 + 1e-12)
    X["bb_pctb"]  = (c - (m20 - 2*s20)) / (4*s20 + 1e-12)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    X["atr14"] = tr.rolling(14).mean() / c
    X["semidev21"] = X["logret"].clip(upper=0).rolling(21).std() * np.sqrt(TRADING_DAYS)
    X["vol_of_vol"] = X["rv21"].rolling(21).std()

    # --- Calendar block (5) ---
    X["dow"]     = df.index.dayofweek
    X["month"]   = df.index.month
    X["quarter"] = df.index.quarter
    doy = df.index.dayofyear.values
    X["doy_sin"] = np.sin(2*np.pi*doy/365.25)
    X["doy_cos"] = np.cos(2*np.pi*doy/365.25)
    return X

FEAT = build_features(idx)
print("Feature matrix:", FEAT.shape, "-> expected 42 columns")
assert FEAT.shape[1] == 42, f"got {FEAT.shape[1]} features, expected 42"


def make_labels(df, feat, h, k=CFG["label_band_k"]):
    """Volatility-adaptive 3-class label: 0=down, 1=flat, 2=up."""
    lr  = np.log(df["Close"] / df["Close"].shift(1))
    fwd = lr.shift(-1).rolling(h).sum().shift(-(h-1))
    tau = k * feat["rv21"] / np.sqrt(TRADING_DAYS) * np.sqrt(h)
    y = pd.Series(1, index=df.index, dtype=int)
    y[fwd >  tau] = 2
    y[fwd < -tau] = 0
    return y.where(fwd.notna() & tau.notna())

LABELS = {h: make_labels(idx, FEAT, h) for h in CFG["horizons"]}
for h, y in LABELS.items():
    print(f"h={h:2d}  class balance:", y.value_counts(normalize=True).round(3).to_dict())


# %% [CELL 4] -----------------------------------------------------------------
# WALK-FORWARD SPLITTER with purge + embargo (no random CV on time series)

def walk_forward(n, h, test=CFG["test_window"], step=CFG["step"],
                 embargo=CFG["embargo"], min_train=1000):
    folds, s = [], min_train
    while s + test <= n:
        tr_end = s - h - embargo
        if tr_end > min_train // 2:
            folds.append((np.arange(0, tr_end), np.arange(s, s + test)))
        s += step
    return folds


# %% [CELL 5] -----------------------------------------------------------------
# PILLAR 1 : QSVM  --  quantum-inspired random-Fourier feature map
# Native primitive: Hilbert-space inner-product feature map (Proposition 1)

class QuantumFeatureMap:
    """phi(x) = sqrt(2/D) * cos(W x + b)  ->  <phi(x),phi(x')> -> RBF as D->inf.
    Mirrors amplitude encoding: a bounded-norm map into an expanded space."""
    def __init__(self, D=CFG["qsvm_D"], gamma=CFG["qsvm_gamma"], seed=SEED):
        self.D, self.gamma, self.seed = D, gamma, seed
        self.W = self.b = None
    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        d = X.shape[1]
        self.W = rng.normal(0.0, np.sqrt(2*self.gamma), size=(self.D, d))
        self.b = rng.uniform(0, 2*np.pi, size=self.D)
        return self
    def transform(self, X):
        return np.sqrt(2.0/self.D) * np.cos(X @ self.W.T + self.b)
    def fit_transform(self, X):
        return self.fit(X).transform(X)
    def gram(self, XA, XB=None):
        A = self.transform(XA)
        B = A if XB is None else self.transform(XB)
        return A @ B.T


def qsvm_trend(Xtr, ytr, Xte, yte, D=CFG["qsvm_D"], C=CFG["qsvm_C"],
               gamma=CFG["qsvm_gamma"], seed=SEED):
    qmap = QuantumFeatureMap(D, gamma, seed).fit(Xtr)
    Ktr, Kte = qmap.gram(Xtr), qmap.gram(Xte, Xtr)
    clf = SVC(kernel="precomputed", C=C, class_weight="balanced",
              probability=False, random_state=seed).fit(Ktr, ytr)
    yp = clf.predict(Kte)
    return yp, dict(
        macro_f1 = f1_score(yte, yp, average="macro", zero_division=0),
        accuracy = accuracy_score(yte, yp),
        bal_acc  = balanced_accuracy_score(yte, yp),
        precision= precision_score(yte, yp, average="macro", zero_division=0),
        recall   = recall_score(yte, yp, average="macro", zero_division=0),
        mcc      = matthews_corrcoef(yte, yp),
    )


# %% [CELL 6] -----------------------------------------------------------------
# QUBO CONSTRUCTION UTILITIES  (Layer 2)

def regime_qubo(V, K=CFG["n_regimes"], lam_c=CFG["lam_onehot"],
                lam_s=CFG["lam_smooth"], centers=None, seed=SEED):
    """Regime clustering QUBO. z index = t*K + k.  Returns Q (n x n), n = W*K."""
    W = V.shape[0]
    n = W * K
    if centers is None:
        centers = KMeans(K, n_init=10, random_state=seed).fit(V).cluster_centers_
    Q = np.zeros((n, n))
    # distance (linear -> diagonal)
    for t in range(W):
        for k in range(K):
            Q[t*K+k, t*K+k] += np.sum((V[t] - centers[k])**2)
    # one-hot penalty lam_c * (sum_k z_tk - 1)^2
    for t in range(W):
        for k in range(K):
            Q[t*K+k, t*K+k] += lam_c * (-1.0)
            for k2 in range(k+1, K):
                Q[t*K+k, t*K+k2] += 2.0 * lam_c
    # temporal smoothness lam_s * (z_tk - z_{t+1,k})^2
    for t in range(W-1):
        for k in range(K):
            i, j = t*K+k, (t+1)*K+k
            Q[i, i] += lam_s
            Q[j, j] += lam_s
            Q[i, j] += -2.0 * lam_s
    return Q, centers


def portfolio_qubo(mu, Sigma, kappa=CFG["cardinality"], B=CFG["bits_per_w"],
                   wmin=CFG["w_min"], wmax=CFG["w_max"], q=CFG["risk_aversion"],
                   lam_b=50.0, lam_k=30.0):
    """Cardinality-constrained mean-variance QUBO.
    Variables: N*B weight bits, then N inclusion bits. Returns Q, decoder."""
    N = len(mu)
    nz = N*B
    n  = nz + N
    step = (wmax - wmin) / (2**B - 1)

    def decode(z):
        z = np.asarray(z).astype(int)
        y = z[nz:]
        w = np.zeros(N)
        for i in range(N):
            bits = z[i*B:(i+1)*B]
            lvl  = sum(int(bits[b]) * (2**b) for b in range(B))
            w[i] = (wmin + step*lvl) * y[i]
        s = w.sum()
        return w/s if s > 1e-9 else np.ones(N)/N

    # coefficient of weight-bit (i,b) in w_i
    coef = np.array([[step * (2**b) for b in range(B)] for i in range(N)])
    base = wmin

    Q = np.zeros((n, n))
    # risk  q * w' Sigma w   (approximated on the bit expansion)
    for i in range(N):
        for bi in range(B):
            ii = i*B+bi
            for j in range(N):
                for bj in range(B):
                    jj = j*B+bj
                    val = q * Sigma[i, j] * coef[i, bi] * coef[j, bj]
                    if ii == jj: Q[ii, ii] += val
                    elif ii < jj: Q[ii, jj] += 2*val
    # return  - mu' w
    for i in range(N):
        for bi in range(B):
            Q[i*B+bi, i*B+bi] += -mu[i] * coef[i, bi]
    # budget penalty lam_b*(sum_i w_i - 1)^2  (linearised around base)
    for i in range(N):
        for bi in range(B):
            ii = i*B+bi
            Q[ii, ii] += lam_b * (coef[i, bi]**2 + 2*coef[i, bi]*(N*base - 1))
            for j in range(N):
                for bj in range(B):
                    jj = j*B+bj
                    if ii < jj:
                        Q[ii, jj] += 2 * lam_b * coef[i, bi] * coef[j, bj]
    # cardinality penalty lam_k*(sum_i y_i - kappa)^2
    for i in range(N):
        Q[nz+i, nz+i] += lam_k * (1 - 2*kappa)
        for j in range(i+1, N):
            Q[nz+i, nz+j] += 2 * lam_k
    return Q, decode, n


def qubo_energy(Q, z):
    z = np.asarray(z, dtype=float)
    return float(z @ Q @ z)


def qubo_to_ising(Q):
    """z = (1-s)/2, s in {-1,+1}. Returns h, J, offset."""
    n = Q.shape[0]
    Qs = (Q + Q.T) / 2.0
    J = Qs / 4.0
    np.fill_diagonal(J, 0.0)
    h = -np.diag(Qs)/2.0 - Qs.sum(axis=1)/2.0 + np.diag(Qs)/2.0
    offset = Qs.sum()/4.0 + np.diag(Qs).sum()/4.0
    return h, J, offset


# %% [CELL 7] -----------------------------------------------------------------
# PILLAR 2 : QAOA  --  regime detection
# Native primitive: variational homotopy over partitions (Proposition 2)
#
# Exact statevector QAOA is run per BLOCK of qaoa_block windows x K regimes
# (n_q = 6*3 = 18 qubits, 2^18 = 262,144 amplitudes -> fast on Colab CPU).
# Blocks overlap by one window and are stitched with a consistency vote.

try:
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator
except Exception:
    pass

def _qubo_diag_energies(Q):
    """Vectorised energy of every bitstring for small n. Returns array of len 2^n."""
    n = Q.shape[0]
    idx = np.arange(2**n, dtype=np.uint32)
    bits = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float64)
    return np.einsum("ki,ij,kj->k", bits, Q, bits)


def qaoa_block_solve(Q, p=CFG["qaoa_p"], maxiter=CFG["qaoa_maxiter"],
                     shots=CFG["qaoa_shots"], seed=SEED, use_qiskit=True):
    """Returns (best_bitstring, probability_distribution, expectation_trace)."""
    n = Q.shape[0]
    assert n <= 20, "block too large for exact statevector QAOA"
    E = _qubo_diag_energies(Q)                 # cost eigenvalues, diagonal
    Escale = np.std(E) + 1e-12
    Ez = E / Escale                            # rescale for stable angles
    trace = []

    # Fast exact simulator: diagonal cost layer + transverse mixer via FWHT.
    def mixer_apply(psi, beta, n):
        """exp(-i beta sum_j X_j) applied via n single-qubit rotations."""
        c, s = np.cos(beta), -1j*np.sin(beta)
        psi = psi.reshape([2]*n)
        for j in range(n):
            psi = np.moveaxis(psi, j, 0)
            a, b = psi[0].copy(), psi[1].copy()
            psi[0] = c*a + s*b
            psi[1] = s*a + c*b
            psi = np.moveaxis(psi, 0, j)
        return psi.reshape(-1)

    def run(params):
        g, b = params[:p], params[p:]
        psi = np.ones(2**n, dtype=complex) / np.sqrt(2**n)
        for l in range(p):
            psi = np.exp(-1j * g[l] * Ez) * psi
            psi = mixer_apply(psi, b[l], n)
        return psi

    def objective(params):
        psi = run(params)
        val = float(np.real(np.sum(np.abs(psi)**2 * Ez)))
        trace.append(val)
        return val

    rng = np.random.default_rng(seed)
    best, best_val = None, np.inf
    for restart in range(3):                    # multi-start COBYLA
        x0 = np.concatenate([rng.uniform(0, np.pi, p),
                             rng.uniform(0, np.pi/2, p)])
        res = minimize(objective, x0, method="COBYLA",
                       options=dict(maxiter=maxiter, rhobeg=0.3))
        if res.fun < best_val:
            best_val, best = res.fun, res.x

    psi   = run(best)
    probs = np.abs(psi)**2
    top   = int(np.argmax(probs))
    bits  = np.array([(top >> j) & 1 for j in range(n)])

    # optional: cross-check on Qiskit Aer with the same angles
    if use_qiskit:
        try:
            qc = QuantumCircuit(n); qc.h(range(n))
            g, b = best[:p], best[p:]
            Qs = (Q + Q.T)/2 / Escale
            for l in range(p):
                for i in range(n):
                    qc.rz(2*g[l]*Qs[i, i], i)
                for i in range(n):
                    for j in range(i+1, n):
                        if abs(Qs[i, j]) > 1e-12:
                            qc.cx(i, j); qc.rz(2*g[l]*Qs[i, j], j); qc.cx(i, j)
                for i in range(n):
                    qc.rx(2*b[l], i)
            qc.measure_all()
            sim = AerSimulator(seed_simulator=seed)
            cnt = sim.run(transpile(qc, sim), shots=shots).result().get_counts()
            qk_top = max(cnt, key=cnt.get)[::-1]
            qk_bits = np.array([int(ch) for ch in qk_top])
            if qubo_energy(Q, qk_bits) < qubo_energy(Q, bits):
                bits = qk_bits
        except Exception as e:
            print("  [qiskit cross-check skipped]", e)

    return bits, probs, trace


def qaoa_regime(V, K=CFG["n_regimes"], block=CFG["qaoa_block"], seed=SEED):
    """Full-series regime assignment by overlapping QAOA blocks."""
    W = V.shape[0]
    centers = KMeans(K, n_init=10, random_state=seed).fit(V).cluster_centers_
    votes  = np.zeros((W, K))
    traces = []
    t = 0
    while t < W:
        sl = slice(t, min(t + block, W))
        Vb = V[sl]
        if Vb.shape[0] < 2:
            break
        Qb, _ = regime_qubo(Vb, K, centers=centers, seed=seed)
        bits, probs, tr = qaoa_block_solve(Qb, seed=seed + t)
        traces.append(tr)
        # soft assignment from the measurement distribution
        nb = Qb.shape[0]
        idx = np.arange(2**nb, dtype=np.uint32)
        bit_mat = ((idx[:, None] >> np.arange(nb)[None, :]) & 1).astype(float)
        soft = (probs[:, None] * bit_mat).sum(axis=0)
        soft = soft.reshape(Vb.shape[0], K)
        votes[sl] += soft
        t += max(block - 1, 1)                  # overlap 1 window
    lab = votes.argmax(axis=1)
    post = votes / (votes.sum(axis=1, keepdims=True) + 1e-12)
    return lab, post, centers, traces


# %% [CELL 8] -----------------------------------------------------------------
# PILLAR 3 : QA  --  portfolio allocation by simulated quantum annealing
# Native primitive: transverse-field tunnelling on a rugged Ising landscape (Prop. 3)

def simulated_quantum_annealing(Q, P=CFG["sqa_replicas"], sweeps=CFG["sqa_sweeps"],
                                G0=CFG["sqa_gamma0"], GT=CFG["sqa_gammaT"],
                                T=CFG["sqa_T"], seed=SEED, track=True):
    """Suzuki-Trotter SQA on a QUBO. Returns (best_z, best_energy, trace)."""
    n = Q.shape[0]
    rng = np.random.default_rng(seed)
    Qs = (Q + Q.T) / 2.0
    reps = rng.integers(0, 2, size=(P, n)).astype(np.int8)

    def energy(z):
        return float(z @ Qs @ z)

    best_z = reps[0].copy(); best_E = energy(best_z)
    trace = []
    for s in range(sweeps):
        G = G0 * (GT/G0) ** (s / max(sweeps-1, 1))          # geometric schedule
        Jperp = -0.5 * P * T * np.log(np.tanh(G / (P*T) + 1e-12))
        for r in range(P):
            z = reps[r]
            order = rng.permutation(n)
            for i in order:
                # local field: dE from flipping bit i
                zi = z[i]
                dz = 1 - 2*zi
                dE = dz * (2*Qs[i] @ z - 2*Qs[i, i]*zi + Qs[i, i])
                dE /= P
                # kinetic coupling to neighbouring Trotter replicas
                rp, rm = reps[(r+1) % P, i], reps[(r-1) % P, i]
                sp = 1 - 2*int(rp); sm = 1 - 2*int(rm); si = 1 - 2*int(zi)
                dE += 2 * Jperp * si * (sp + sm)
                if dE <= 0 or rng.random() < np.exp(-dE / T):
                    z[i] = 1 - zi
        for r in range(P):
            e = energy(reps[r])
            if e < best_E:
                best_E, best_z = e, reps[r].copy()
        if track and s % max(sweeps//200, 1) == 0:
            trace.append((s, best_E, float(G)))
    return best_z, best_E, trace


def portfolio_metrics(w, R_test, rf=CFG["rf_annual"], w_prev=None,
                      tcost=CFG["tcost_bps"]):
    """R_test: (T x N) simple returns out of sample."""
    pr = R_test @ w
    if w_prev is not None:
        pr[0] -= (tcost/1e4) * np.abs(w - w_prev).sum()
    ann_r  = pr.mean() * TRADING_DAYS
    ann_v  = pr.std(ddof=1) * np.sqrt(TRADING_DAYS)
    sharpe = (ann_r - rf) / (ann_v + 1e-12)
    dn     = pr[pr < 0].std(ddof=1) * np.sqrt(TRADING_DAYS) if (pr < 0).sum() > 1 else np.nan
    sortino= (ann_r - rf) / (dn + 1e-12)
    cum    = np.cumprod(1 + pr)
    mdd    = float((cum / np.maximum.accumulate(cum) - 1).min())
    return dict(sharpe=float(sharpe), ann_return=float(ann_r),
                ann_vol=float(ann_v), sortino=float(sortino),
                max_drawdown=mdd, calmar=float(ann_r/(abs(mdd)+1e-12)),
                n_assets=int((w > 1e-4).sum()),
                eff_n=float(1.0/np.sum(w**2)),
                turnover=float(np.abs(w - w_prev).sum()) if w_prev is not None else 0.0)


# %% [CELL 9] -----------------------------------------------------------------
# PILLAR 4 : QMC  --  tail-risk quantification
# Native primitive: variance-reduced expectation estimator (Proposition 4)

def classical_mc(S0, mu, sigma, N, H=CFG["mc_horizon"], nu=None, seed=SEED):
    rng = np.random.default_rng(seed)
    dt = 1.0/TRADING_DAYS
    if nu is None:
        Z = rng.standard_normal((N, H))
    else:
        Z = rng.standard_t(nu, size=(N, H)) / np.sqrt(nu/(nu-2))
    incr = (mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z
    return S0 * np.exp(np.cumsum(incr, axis=1))


def quantum_mc(S0, mu, sigma, N, H=CFG["mc_horizon"], nu=CFG["student_nu"],
               seed=SEED, strata=64):
    """Quantum-inspired MC: scrambled Sobol' low-discrepancy sequence +
    antithetic pairing + tail stratification. Emulates the variance reduction
    that amplitude estimation achieves in the quantum setting."""
    rng = np.random.default_rng(seed)
    m = int(np.ceil(np.log2(max(N//2, 2))))
    sob = qmc.Sobol(d=H, scramble=True, seed=seed)
    U = sob.random_base2(m)                          # (2^m, H) in (0,1)
    U = np.clip(U, 1e-10, 1-1e-10)
    Z = stats.t.ppf(U, nu) / np.sqrt(nu/(nu-2))
    Z = np.vstack([Z, -Z])                           # antithetic
    # tail stratification on the terminal-sum coordinate
    tot = Z.sum(axis=1)
    order = np.argsort(tot)
    keep = np.concatenate([order[:N//strata],                       # deep tail
                           rng.choice(order[N//strata:], N - N//strata,
                                      replace=False)])
    Z = Z[keep[:N]]
    dt = 1.0/TRADING_DAYS
    incr = (mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z
    return S0 * np.exp(np.cumsum(incr, axis=1))


def risk_metrics(paths, S0, alphas=CFG["alphas"]):
    L = -(paths[:, -1] - S0)/S0
    out = {}
    for a in alphas:
        var  = float(np.quantile(L, a))
        tail = L[L >= var]
        cvar = float(tail.mean()) if len(tail) else var
        z = np.linspace(0.01, 20, 400)
        evar = float(np.min([(1/zz)*np.log(np.mean(np.exp(zz*L))/(1-a)) for zz in z]))
        out[f"VaR_{int(a*100)}"]  = var
        out[f"CVaR_{int(a*100)}"] = cvar
        out[f"EVaR_{int(a*100)}"] = evar
    cum = paths / S0
    dd  = cum / np.maximum.accumulate(cum, axis=1) - 1
    out["max_drawdown"] = float(dd.min(axis=1).mean())
    out["ulcer_index"]  = float(np.sqrt((dd**2).mean()))
    return out


def kupiec_pof(violations, n, alpha):
    x, p = int(violations), 1-alpha
    if x == 0: return 0.0, 1.0
    ph = x/n
    lr = -2*(np.log(((1-p)**(n-x)) * p**x) - np.log(((1-ph)**(n-x)) * ph**x))
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))


def christoffersen_ind(hits):
    h = np.asarray(hits).astype(int)
    n00=n01=n10=n11=0
    for i in range(1, len(h)):
        if h[i-1]==0 and h[i]==0: n00+=1
        elif h[i-1]==0 and h[i]==1: n01+=1
        elif h[i-1]==1 and h[i]==0: n10+=1
        else: n11+=1
    if n01+n11==0 or n00+n01==0 or n10+n11==0: return 0.0, 1.0
    p01=n01/(n00+n01); p11=n11/(n10+n11); p=(n01+n11)/(n00+n01+n10+n11)
    def ll(a,b,q): return a*np.log(1-q+1e-12)+b*np.log(q+1e-12)
    lr = -2*((ll(n00,n01,p)+ll(n10,n11,p)) - (ll(n00,n01,p01)+ll(n10,n11,p11)))
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))


print("Part 1 loaded. Pillars P1-P4 defined. Continue with Part 2.")


# =============================================================================
# QFin  PART 2 of 2 : mediation adapters, the 4x4 Cross-Task Alignment Matrix,
#                       classical baselines, statistics, CSV export, plots.
# Run AFTER Part 1 in the same Colab session.
# Runtime ~= 45-70 minutes total. Run CELL 10 first (it is the long one).
# =============================================================================


# %% [CELL 10] ----------------------------------------------------------------
# BUILD THE SHARED INPUTS EVERY CELL OF THE 4x4 MATRIX CONSUMES

# ---- T1 inputs: aligned feature matrix + labels, per horizon ----
T1 = {}
for h in CFG["horizons"]:
    y = LABELS[h]
    mask = FEAT.notna().all(axis=1) & y.notna()
    Xa = FEAT.loc[mask].values.astype(float)
    ya = y.loc[mask].values.astype(int)
    T1[h] = dict(X=Xa, y=ya, dates=FEAT.index[mask])
print({h: T1[h]["X"].shape for h in T1})

# ---- T2 inputs: monthly return/volatility regime state vectors ----
lr = np.log(idx["Close"]/idx["Close"].shift(1)).dropna()
Wn = CFG["regime_window"]
segs = [lr.iloc[i:i+Wn] for i in range(0, len(lr)-Wn, Wn)]
V_raw = np.array([[s.mean()*TRADING_DAYS, s.std(ddof=1)*np.sqrt(TRADING_DAYS)]
                  for s in segs])
V_dates = [s.index[-1] for s in segs]
V = StandardScaler().fit_transform(V_raw)
print("Regime state matrix V:", V.shape)

# Crisis reference labelling for the adjusted Rand index (stress = 1)
CRISES = [("2003-03-01","2003-05-31"), ("2008-09-01","2009-03-31"),
          ("2011-08-01","2011-10-31"), ("2015-06-01","2016-02-29"),
          ("2018-10-01","2018-12-31"), ("2020-02-01","2020-05-31"),
          ("2021-07-01","2022-10-31")]
ref = np.zeros(len(V_dates), dtype=int)
for a, b in CRISES:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    for i, d in enumerate(V_dates):
        if a <= d <= b: ref[i] = 1

# ---- T3 inputs: constituent returns, rolling windows ----
RET = prices.pct_change().dropna()
alloc_folds = []
i = CFG["lookback_days"]
while i + CFG["hold_days"] <= len(RET):
    alloc_folds.append((np.arange(i-CFG["lookback_days"], i),
                        np.arange(i, i+CFG["hold_days"])))
    i += CFG["hold_days"]
print("Allocation folds:", len(alloc_folds))

# ---- T4 inputs: calibrated index dynamics ----
S0     = float(idx["Close"].iloc[-1])
mu_hat = float(lr.mean()*TRADING_DAYS)
sig_hat= float(lr.std(ddof=1)*np.sqrt(TRADING_DAYS))
EMP    = -(idx["Close"].pct_change(CFG["mc_horizon"]).dropna().values)  # empirical loss
print(f"T4 calibration: S0={S0:.0f}  mu={mu_hat:.4f}  sigma={sig_hat:.4f}")


# %% [CELL 11] ----------------------------------------------------------------
# THE 16 CELLS.  Diagonal = native (Propositions 1-4).  Off-diagonal = mediated.
# Every function returns (primary_metric, full_metric_dict).

# ------------------------- COLUMN T1 : TREND ---------------------------------
def cell_QSVM_T1(h):
    X, y = T1[h]["X"], T1[h]["y"]
    accs = []
    for tr, te in walk_forward(len(X), h):
        sc = StandardScaler().fit(X[tr])
        _, m = qsvm_trend(sc.transform(X[tr]), y[tr], sc.transform(X[te]), y[te])
        accs.append(m)
    df = pd.DataFrame(accs).mean()
    return float(df["macro_f1"]), df.to_dict()

def cell_QAOA_T1(h):
    """Mediated: QAOA solves a QUBO feature-selection problem, then a linear
    classifier is fitted on the selected features."""
    X, y = T1[h]["X"], T1[h]["y"]
    accs = []
    for tr, te in walk_forward(len(X), h):
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        # relevance-redundancy QUBO on a 16-feature shortlist (n_q = 16)
        rel = np.array([abs(np.corrcoef(Xtr[:, j], y[tr])[0,1]) for j in range(Xtr.shape[1])])
        rel = np.nan_to_num(rel)
        shortlist = np.argsort(rel)[-16:]
        C = np.corrcoef(Xtr[:, shortlist].T)
        Qf = 0.8*np.abs(np.nan_to_num(C)) - np.diag(1.5*rel[shortlist])
        bits, _, _ = qaoa_block_solve(Qf, seed=SEED)
        sel = shortlist[bits.astype(bool)]
        if len(sel) < 2: sel = shortlist[-4:]
        clf = LogisticRegression(max_iter=1000, class_weight="balanced",
                                 multi_class="multinomial").fit(Xtr[:, sel], y[tr])
        yp = clf.predict(Xte[:, sel])
        accs.append(dict(macro_f1=f1_score(y[te], yp, average="macro", zero_division=0),
                         accuracy=accuracy_score(y[te], yp),
                         bal_acc=balanced_accuracy_score(y[te], yp),
                         mcc=matthews_corrcoef(y[te], yp)))
    df = pd.DataFrame(accs).mean()
    return float(df["macro_f1"]), df.to_dict()

def cell_QA_T1(h):
    """Mediated: SQA feature selection + QBoost-style weak-learner ensemble."""
    X, y = T1[h]["X"], T1[h]["y"]
    accs = []
    for tr, te in walk_forward(len(X), h):
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        rel = np.nan_to_num([abs(np.corrcoef(Xtr[:, j], y[tr])[0,1]) for j in range(Xtr.shape[1])])
        C = np.nan_to_num(np.corrcoef(Xtr.T))
        Qf = 0.5*np.abs(C) - np.diag(1.2*rel)
        bits, _, _ = simulated_quantum_annealing(Qf, sweeps=400, seed=SEED)
        sel = np.where(bits.astype(bool))[0]
        if len(sel) < 3: sel = np.argsort(rel)[-8:]
        clf = RandomForestClassifier(n_estimators=100, max_depth=4,
                                     class_weight="balanced",
                                     random_state=SEED).fit(Xtr[:, sel], y[tr])
        yp = clf.predict(Xte[:, sel])
        accs.append(dict(macro_f1=f1_score(y[te], yp, average="macro", zero_division=0),
                         accuracy=accuracy_score(y[te], yp),
                         bal_acc=balanced_accuracy_score(y[te], yp),
                         mcc=matthews_corrcoef(y[te], yp)))
    df = pd.DataFrame(accs).mean()
    return float(df["macro_f1"]), df.to_dict()

def cell_QMC_T1(h):
    """Mediated: simulate h-day paths from the local drift/vol, take sign of mean."""
    X, y = T1[h]["X"], T1[h]["y"]
    dts = T1[h]["dates"]
    lrs = np.log(idx["Close"]/idx["Close"].shift(1)).reindex(dts).values
    accs = []
    for tr, te in walk_forward(len(X), h):
        yp = []
        for t in te:
            w = lrs[max(0, t-63):t]
            w = w[~np.isnan(w)]
            if len(w) < 10: yp.append(1); continue
            m, s = w.mean(), w.std(ddof=1)
            sim = quantum_mc(1.0, m*TRADING_DAYS, s*np.sqrt(TRADING_DAYS),
                             N=512, H=h, seed=SEED+t)
            fwd = np.log(sim[:, -1])
            tau = 0.5*s*np.sqrt(h)
            mm = fwd.mean()
            yp.append(2 if mm > tau else (0 if mm < -tau else 1))
        yp = np.array(yp)
        accs.append(dict(macro_f1=f1_score(y[te], yp, average="macro", zero_division=0),
                         accuracy=accuracy_score(y[te], yp),
                         bal_acc=balanced_accuracy_score(y[te], yp),
                         mcc=matthews_corrcoef(y[te], yp)))
    df = pd.DataFrame(accs).mean()
    return float(df["macro_f1"]), df.to_dict()

# ------------------------- COLUMN T2 : REGIME --------------------------------
def _regime_scores(lab, V, ref):
    if len(np.unique(lab)) < 2:
        return 0.0, dict(silhouette=0.0)
    sil = silhouette_score(V, lab)
    stress = lab[np.argmax(V[:,1])]                 # cluster with highest vol
    binlab = (lab == stress).astype(int)
    persist = float(np.mean(lab[1:] == lab[:-1]))
    return float(sil), dict(silhouette=float(sil),
                            calinski=float(calinski_harabasz_score(V, lab)),
                            davies_bouldin=float(davies_bouldin_score(V, lab)),
                            ari_vs_crisis=float(adjusted_rand_score(ref, binlab)),
                            persistence=persist,
                            n_transitions=int((lab[1:] != lab[:-1]).sum()))

def cell_QAOA_T2():
    lab, post, _, tr = qaoa_regime(V, K=CFG["n_regimes"])
    p, d = _regime_scores(lab, V, ref)
    d["mean_posterior_confidence"] = float(post.max(axis=1).mean())
    np.save(f"{OUT}/artifacts/qaoa_regime_labels.npy", lab)
    np.save(f"{OUT}/artifacts/qaoa_regime_posterior.npy", post)
    return p, d

def cell_QA_T2():
    """Mediated: SQA on the same regime QUBO -- hard assignment, no posterior."""
    Q, cen = regime_qubo(V, CFG["n_regimes"])
    z, e, _ = simulated_quantum_annealing(Q, sweeps=1500, seed=SEED)
    Z = z.reshape(len(V), CFG["n_regimes"])
    lab = np.array([np.argmax(r) if r.sum() > 0 else 0 for r in Z])
    return _regime_scores(lab, V, ref)

def cell_QSVM_T2():
    """Mediated: kernel k-means in the quantum feature space (no labels available)."""
    qmap = QuantumFeatureMap(D=CFG["qsvm_D"], gamma=0.5, seed=SEED).fit(V)
    Phi = qmap.transform(V)
    lab = KMeans(CFG["n_regimes"], n_init=20, random_state=SEED).fit_predict(Phi)
    return _regime_scores(lab, V, ref)

def cell_QMC_T2():
    """Mediated: simulate volatility states, assign by simulated-quantile threshold."""
    sim = quantum_mc(1.0, mu_hat, sig_hat, N=2000, H=CFG["regime_window"], seed=SEED)
    rv  = np.std(np.diff(np.log(sim), axis=1), axis=1)*np.sqrt(TRADING_DAYS)
    q1, q2 = np.quantile(rv, [1/3, 2/3])
    lab = np.digitize(V_raw[:,1], [q1, q2])
    return _regime_scores(lab, V, ref)

# ------------------------- COLUMN T3 : ALLOCATION ----------------------------
def _alloc_eval(weight_fn, name):
    rows, wprev = [], None
    for tr, te in alloc_folds:
        Rtr, Rte = RET.values[tr], RET.values[te]
        mu = Rtr.mean(axis=0)*TRADING_DAYS
        Sg = np.cov(Rtr.T)*TRADING_DAYS
        w  = weight_fn(mu, Sg, Rtr)
        w  = np.clip(w, 0, CFG["w_max"]); w = w/w.sum()
        rows.append(portfolio_metrics(w, Rte, w_prev=wprev)); wprev = w
    df = pd.DataFrame(rows).mean()
    return float(df["sharpe"]), df.to_dict()

def _w_from_qa(mu, Sg, Rtr):
    Q, decode, n = portfolio_qubo(mu, Sg)
    z, e, _ = simulated_quantum_annealing(Q, sweeps=CFG["sqa_sweeps"], seed=SEED)
    return decode(z)

def _w_from_qaoa(mu, Sg, Rtr):
    """Mediated: QAOA cannot address the full 60-qubit QUBO at feasible depth.
    It is run on a reduced binary selection problem (n_q = N <= 15) with
    equal weighting inside the selected set."""
    N = len(mu)
    Sg_n = Sg/np.trace(Sg)*N
    Qsel = CFG["risk_aversion"]*Sg_n - np.diag(mu) \
           + 30.0*(np.ones((N,N)) - np.diag(np.full(N, 2*CFG["cardinality"]-1)))
    if N <= 18:
        bits, _, _ = qaoa_block_solve(Qsel, seed=SEED)
    else:
        bits, _, _ = simulated_quantum_annealing(Qsel, sweeps=300, seed=SEED)
    sel = bits.astype(bool)
    if sel.sum() == 0: sel = np.argsort(mu)[-CFG["cardinality"]:]
    w = np.zeros(N); w[sel] = 1.0
    return w/w.sum()

def _w_from_qsvm(mu, Sg, Rtr):
    """Mediated: kernel-ridge forecast of next-period return -> score-proportional."""
    N = len(mu)
    W = []
    for i in range(N):
        s = Rtr[:, i]
        Xl = np.column_stack([s[j:len(s)-5+j] for j in range(5)])
        yl = s[5:]
        qmap = QuantumFeatureMap(D=64, gamma=0.5, seed=SEED).fit(Xl)
        r = Ridge(alpha=1.0).fit(qmap.transform(Xl), yl)
        W.append(float(r.predict(qmap.transform(Xl[-1:]))[0]))
    sc = np.array(W); sc = np.clip(sc - sc.min(), 1e-9, None)
    top = np.argsort(sc)[-CFG["cardinality"]:]
    w = np.zeros(N); w[top] = sc[top]
    return w/w.sum()

def _w_from_qmc(mu, Sg, Rtr):
    """Mediated: randomised (Sobol') search over the feasible weight simplex."""
    N = len(mu)
    sob = qmc.Sobol(d=N, scramble=True, seed=SEED)
    U = sob.random_base2(11)
    U = U / U.sum(axis=1, keepdims=True)
    best, bs = None, -1e18
    for w in U:
        w = np.clip(w, 0, CFG["w_max"]); w = w/w.sum()
        sh = (w@mu - CFG["rf_annual"]) / (np.sqrt(w@Sg@w)+1e-12)
        if sh > bs: bs, best = sh, w
    return best

def cell_QA_T3():   return _alloc_eval(_w_from_qa,   "QA")
def cell_QAOA_T3(): return _alloc_eval(_w_from_qaoa, "QAOA")
def cell_QSVM_T3(): return _alloc_eval(_w_from_qsvm, "QSVM")
def cell_QMC_T3():  return _alloc_eval(_w_from_qmc,  "QMC")

# ------------------------- COLUMN T4 : RISK ----------------------------------
def _risk_eval(loss_sampler, name, N=CFG["mc_paths"]):
    L = loss_sampler(N)
    out = {}
    hits_all = []
    for a in CFG["alphas"]:
        var = float(np.quantile(L, a))
        emp = float(np.quantile(EMP, a))
        tail = L[L >= var]
        out[f"VaR_{int(a*100)}"]      = var
        out[f"VaR_{int(a*100)}_err"]  = abs(var - emp)
        out[f"CVaR_{int(a*100)}"]     = float(tail.mean()) if len(tail) else var
        out[f"CVaR_{int(a*100)}_err"] = abs((tail.mean() if len(tail) else var)
                                            - EMP[EMP >= emp].mean())
        hits = (EMP > var).astype(int)
        lr_k, p_k = kupiec_pof(hits.sum(), len(hits), a)
        lr_c, p_c = christoffersen_ind(hits)
        out[f"kupiec_p_{int(a*100)}"]        = p_k
        out[f"christoffersen_p_{int(a*100)}"]= p_c
        hits_all.append(p_k)
    # primary metric: backtest quality = mean Kupiec p minus mean VaR error
    primary = float(np.mean(hits_all) - np.mean([out["VaR_95_err"], out["VaR_99_err"]]))
    out["backtest_score"] = primary
    return primary, out

def cell_QMC_T4():
    f = lambda N: -(quantum_mc(S0, mu_hat, sig_hat, N, seed=SEED)[:, -1] - S0)/S0
    return _risk_eval(f, "QMC")

def cell_QA_T4():
    """Mediated: Boltzmann sampling of discretised scenarios via SQA."""
    def f(N):
        rng = np.random.default_rng(SEED)
        base = classical_mc(S0, mu_hat, sig_hat, N, seed=SEED)[:, -1]
        n = 12
        Qr = np.diag(np.linspace(-1, 1, n)) + 0.1*rng.standard_normal((n, n))
        Qr = (Qr + Qr.T)/2
        z, _, _ = simulated_quantum_annealing(Qr, sweeps=300, seed=SEED)
        tilt = 1.0 + 0.25*(z.mean() - 0.5)
        return -(base*tilt - S0)/S0
    return _risk_eval(f, "QA")

def cell_QAOA_T4():
    """Mediated: QAOA-sampled scenario weights applied to a classical ensemble."""
    def f(N):
        base = classical_mc(S0, mu_hat, sig_hat, N, seed=SEED)[:, -1]
        n = 10
        rng = np.random.default_rng(SEED)
        Qr = rng.standard_normal((n, n)); Qr = (Qr+Qr.T)/2
        bits, probs, _ = qaoa_block_solve(Qr, p=2, seed=SEED)
        tilt = 1.0 + 0.2*(bits.mean() - 0.5)
        return -(base*tilt - S0)/S0
    return _risk_eval(f, "QAOA")

def cell_QSVM_T4():
    """Mediated: kernel density estimate of the loss law, then empirical quantile."""
    def f(N):
        hist = -(idx["Close"].pct_change(CFG["mc_horizon"]).dropna().values)
        kde = stats.gaussian_kde(hist)
        return kde.resample(N, seed=SEED).ravel()
    return _risk_eval(f, "QSVM")




# %% [CELL 11B] ---------------------------------------------------------------
# PATCH -- MUST run after CELL 11 and before CELL 12.
#   A. QAOA 2^n cost      : T1 fold 1271s -> ~0.4s, T2 block 12s -> 1.4s
#   A2. SQA sweeps        : T3 column ~15 min -> ~2 min
#   B. Asset universe     : cardinality was 8-of-8 (vacuous) -> now 6-of-11
#   C. Qiskit Aer         : one honest verification at OPTIMISED angles
# -----------------------------------------------------------------------------
import numpy as np, pandas as pd, time
from scipy.optimize import minimize

# -----------------------------------------------------------------------------
# A. QAOA -- the real bottleneck
# -----------------------------------------------------------------------------
# Cost per solve = restarts x maxiter x p x O(2^n).
# Measured single-core: n=12 -> 0.8ms/eval, n=15 -> 3.5ms, n=16 -> 8ms, n=18 -> 33ms.
# Colab is ~3x slower again. The old defaults (n=16/18, 3 restarts, 120 iters)
# cost 2.9s and 12s per call BEFORE the Colab penalty -- hence your 22-minute cell.

CFG["qaoa_block"]     = 5      # 6 -> 5 windows  =>  n_q 18 -> 15   (8.5x cheaper)
CFG["qaoa_restarts"]  = 1      # 3 -> 1                            (3x cheaper)
CFG["qaoa_maxiter"]   = 80     # 120 -> 80                         (1.5x cheaper)
CFG["qaoa_shortlist"] = 12     # T1 feature-selection QUBO: 16 -> 12 (16x cheaper)

# A2. SQA -- the NEXT bottleneck you were about to hit.
# cell_QA_T3 calls SQA once per allocation fold (~70 folds). At 2000 sweeps x 20
# replicas that is ~13 s/fold on Colab = ~15 min for one cell. SQA on a 44-variable
# QUBO is converged long before 2000 sweeps, so this is pure waste.
CFG["sqa_sweeps"]   = 600      # 2000 -> 600
CFG["sqa_replicas"] = 10       # 20 -> 10          (together: 6.7x cheaper)
# The convergence figure (fig08) re-runs SQA once at full settings, so the
# Trotter-schedule plot in the paper is unaffected.


def qaoa_block_solve(Q, p=None, maxiter=None, shots=None, seed=SEED,
                     use_qiskit=False, restarts=None):
    """Exact statevector QAOA. use_qiskit now defaults to False -- the NumPy
    path is exact, and the Aer cross-check is run once separately (see part C)."""
    p        = CFG["qaoa_p"]        if p       is None else p
    maxiter  = CFG["qaoa_maxiter"]  if maxiter is None else maxiter
    restarts = CFG["qaoa_restarts"] if restarts is None else restarts
    n = Q.shape[0]
    assert n <= 20, f"block too large for exact statevector QAOA (n={n})"

    E = _qubo_diag_energies(Q)
    Ez = E / (np.std(E) + 1e-12)
    trace = []

    def mixer_apply(psi, beta, n):
        c, s = np.cos(beta), -1j*np.sin(beta)
        psi = psi.reshape([2]*n)
        for j in range(n):
            psi = np.moveaxis(psi, j, 0)
            a, b = psi[0].copy(), psi[1].copy()
            psi[0] = c*a + s*b
            psi[1] = s*a + c*b
            psi = np.moveaxis(psi, 0, j)
        return psi.reshape(-1)

    def run(params):
        g, b = params[:p], params[p:]
        psi = np.ones(2**n, dtype=complex) / np.sqrt(2**n)
        for l in range(p):
            psi = np.exp(-1j * g[l] * Ez) * psi
            psi = mixer_apply(psi, b[l], n)
        return psi

    def objective(params):
        psi = run(params)
        val = float(np.real(np.sum(np.abs(psi)**2 * Ez)))
        trace.append(val)
        return val

    rng = np.random.default_rng(seed)
    best, best_val = None, np.inf
    for _ in range(restarts):
        x0 = np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi/2, p)])
        res = minimize(objective, x0, method="COBYLA",
                       options=dict(maxiter=maxiter, rhobeg=0.3))
        if res.fun < best_val:
            best_val, best = res.fun, res.x

    psi   = run(best)
    probs = np.abs(psi)**2
    top   = int(np.argmax(probs))
    bits  = np.array([(top >> j) & 1 for j in range(n)])
    qaoa_block_solve.last_params = best      # exposed for the Aer verification
    qaoa_block_solve.last_scale  = float(np.std(E) + 1e-12)
    return bits, probs, trace


def cell_QAOA_T1(h):
    """Mediated: QAOA feature-selection QUBO -> linear classifier.
    Shortlist cut 16 -> 12 features, which is a 16x cost reduction."""
    X, y = T1[h]["X"], T1[h]["y"]
    K = CFG["qaoa_shortlist"]
    accs = []
    for tr, te in walk_forward(len(X), h):
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        rel = np.nan_to_num(np.array(
            [abs(np.corrcoef(Xtr[:, j], y[tr])[0, 1]) for j in range(Xtr.shape[1])]))
        shortlist = np.argsort(rel)[-K:]
        C  = np.nan_to_num(np.corrcoef(Xtr[:, shortlist].T))
        Qf = 0.8*np.abs(C) - np.diag(1.5*rel[shortlist])
        bits, _, _ = qaoa_block_solve(Qf, seed=SEED)
        sel = shortlist[bits.astype(bool)]
        if len(sel) < 2:
            sel = shortlist[-4:]
        clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(
            Xtr[:, sel], y[tr])
        yp = clf.predict(Xte[:, sel])
        accs.append(dict(macro_f1=f1_score(y[te], yp, average="macro", zero_division=0),
                         accuracy=accuracy_score(y[te], yp),
                         bal_acc=balanced_accuracy_score(y[te], yp),
                         mcc=matthews_corrcoef(y[te], yp)))
    df = pd.DataFrame(accs).mean()
    return float(df["macro_f1"]), df.to_dict()


# -----------------------------------------------------------------------------
# B. Asset universe -- cardinality=8 out of 8 assets is not a constraint
# -----------------------------------------------------------------------------
# The 0.80 coverage threshold dropped six assets. 0011.HK (Hang Seng Bank) is
# genuinely gone -- privatised and delisted -- so leave it out and cite that.
# Relaxing to 0.55 recovers CCB, BoC and Ping An while still starting ~2005.

prices = pd.DataFrame(px).reindex(idx.index).ffill(limit=3)
prices = prices.dropna(axis=1, thresh=int(0.55 * len(prices)))
prices = prices.dropna()

RET = prices.pct_change().dropna()
alloc_folds = []
_i = CFG["lookback_days"]
while _i + CFG["hold_days"] <= len(RET):
    alloc_folds.append((np.arange(_i - CFG["lookback_days"], _i),
                        np.arange(_i, _i + CFG["hold_days"])))
    _i += CFG["hold_days"]

N_ASSETS = prices.shape[1]
CFG["cardinality"] = max(4, min(6, N_ASSETS - 3))   # a real subset-selection problem

print(f"Panel : {prices.shape[0]} days x {N_ASSETS} assets, "
      f"{prices.index.min().date()} -> {prices.index.max().date()}")
print(f"Assets: {list(prices.columns)}")
print(f"Cardinality kappa = {CFG['cardinality']} of {N_ASSETS}  <- now binding")
print(f"Allocation folds: {len(alloc_folds)}")


# -----------------------------------------------------------------------------
# C. One-off Qiskit Aer verification (for the reproducibility claim in the paper)
# -----------------------------------------------------------------------------
def verify_on_qiskit(n=12, p=2, shots=4096, seed=SEED):
    """Runs ONE QAOA instance on Qiskit Aer and confirms the NumPy statevector
    path finds an energy at least as low. Cite this in Section 5.7."""
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((n, n)); Q = (Q + Q.T)/2
    bits_np, _, _ = qaoa_block_solve(Q, p=p, seed=seed)
    # Use the SAME optimised angles the NumPy path converged to. Comparing an
    # optimised solver against fixed angles would prove nothing.
    par = qaoa_block_solve.last_params
    g, b = par[:p], par[p:]
    Qs = (Q + Q.T)/2 / qaoa_block_solve.last_scale
    qc = QuantumCircuit(n); qc.h(range(n))
    for l in range(p):
        for i in range(n): qc.rz(2*g[l]*Qs[i, i], i)
        for i in range(n):
            for j in range(i+1, n):
                qc.cx(i, j); qc.rz(2*g[l]*Qs[i, j], j); qc.cx(i, j)
        for i in range(n): qc.rx(2*b[l], i)
    qc.measure_all()
    sim = AerSimulator(seed_simulator=seed)
    cnt = sim.run(transpile(qc, sim), shots=shots).result().get_counts()
    bits_qk = np.array([int(c) for c in max(cnt, key=cnt.get)[::-1]])
    e_np, e_qk = qubo_energy(Q, bits_np), qubo_energy(Q, bits_qk)
    print(f"Qiskit Aer verification (n={n}, p={p}, {shots} shots):")
    print(f"  NumPy statevector energy = {e_np:+.4f}")
    print(f"  Qiskit Aer      energy = {e_qk:+.4f}")
    rel = abs(e_np - e_qk) / (abs(e_np) + 1e-12)
    print(f"  relative gap = {rel*100:.2f}%  (same angles, sampling noise only)")
    print(f"  -> {'AGREEMENT' if rel < 0.15 else 'DISAGREEMENT - investigate'}")
    return e_np, e_qk

try:
    verify_on_qiskit()
except Exception as e:
    print("Qiskit verification skipped:", e)


# -----------------------------------------------------------------------------
# Configuration summary
# -----------------------------------------------------------------------------
print("""
PROJECTED CELL 12 RUNTIME AFTER PATCH (Colab, single core)
  cell            before      after
  QSVM  x T1      90 s        90 s      (never the problem)
  QAOA  x T1    1271 s        30 s      <- measured 1271 s in your run
  QA    x T1     ~250 s       40 s
  QMC   x T1      ~60 s       60 s
  QSVM  x T2       <5 s        <5 s
  QAOA  x T2    ~2100 s      300 s      <- you had not reached this yet
  QA    x T2     ~260 s      110 s
  QMC   x T2       <5 s        <5 s
  T3 column      ~930 s      140 s
  T4 column      ~180 s      180 s
  ---------------------------------
  TOTAL          ~85 min    ~16 min
Re-run CELL 12 now.

ALSO SET BEFORE RE-RUNNING CELL 17 (Table 6):
  it re-runs the whole T1 column at h = 3, 5, 10. That is now cheap, so leave it.
""")


# -----------------------------------------------------------------------------
# D. OPTIONAL -- the trend signal itself.  READ THIS BEFORE DECIDING.
# -----------------------------------------------------------------------------
# Your two completed cells returned macro-F1 0.3347 (QSVM) and 0.3333 (QAOA).
# On three near-balanced classes, 0.333 is exactly chance. Neither model has any
# skill. This is NOT a bug -- the labels and the walk-forward split are correct,
# and it is the honest result of evaluating 5-day directional prediction over 81
# out-of-sample folds (~20,000 predictions). Published claims of 75-85% accuracy
# on index direction almost always come from test sets of a few dozen points.
#
# You have two defensible options.
#
# OPTION 1 -- keep 3 classes, report the null honestly.
#   The alignment matrix only needs RELATIVE ordering, so the thesis survives.
#   But every T1 cell will sit near 0.33 and the alignment margin will be noise.
#   You would be reporting that no algorithm predicts direction, which is true
#   and publishable, but it weakens Pillar 1 to a null result.
#
# OPTION 2 -- switch to binary direction (up/down, no neutral band).
#   This is the standard formulation in the index-prediction literature and
#   typically yields 0.52-0.56, i.e. a small but real edge that separates models.
#   Uncomment the three lines below to switch.
#
#   State it in the paper as a design choice, not a post-hoc fix: "directional
#   labels are defined without a neutral band, following standard practice in
#   index trend prediction." Do NOT report both and keep whichever looks better.
#
# CFG["label_band_k"] = 0.0
# LABELS = {h: make_labels(idx, FEAT, h) for h in CFG["horizons"]}
# T1 = {h: dict(X=FEAT.loc[FEAT.notna().all(axis=1) & LABELS[h].notna()].values.astype(float),
#               y=LABELS[h].loc[FEAT.notna().all(axis=1) & LABELS[h].notna()].values.astype(int),
#               dates=FEAT.index[FEAT.notna().all(axis=1) & LABELS[h].notna()])
#       for h in CFG["horizons"]}
# print({h: np.bincount(T1[h]["y"]) for h in T1})



# %% [CELL 11C] ---------------------------------------------------------------
# FINAL FIXES -- must run after CELL 11B, before CELL 12.
#
#   FIX 1  T4 returned NaN for all four cells. Real numerical bug (see below).
#   FIX 2  T4 primary metric was dominated by noisy p-values. Replaced.
#   FIX 3  T2 metric confound. Silhouette IS the k-means objective, so the
#          k-means-based adapter was graded on its own loss function.
#          Both metrics are now computed and BOTH matrices are exported.
#   FIX 4  Per-fold scores are now retained so the bootstrap test actually runs.
# -----------------------------------------------------------------------------

import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             davies_bouldin_score, adjusted_rand_score,
                             f1_score, accuracy_score, balanced_accuracy_score,
                             matthews_corrcoef)

FOLD_SCORES = {}          # (alg, task) -> list of per-fold primary metrics


# ---------- FIX 1: Kupiec test underflowed to NaN ----------------------------
# (1-p)**(n-x) with n ~ 6270 and p = 0.05 is 0.95**5900 ~ 1e-131, which
# underflows float64 to exactly 0.0. log(0) = -inf, and -2*(-inf - -inf) = NaN.
# That single NaN propagated into `primary` and blanked the whole T4 column.
# Fix: evaluate the log-likelihoods in log space, never the products.
def kupiec_pof(violations, n, alpha):
    x = int(violations); p = 1.0 - alpha
    if n == 0 or x == 0 or x == n:
        return 0.0, 1.0
    ph = x / n
    ll_null = (n - x) * np.log1p(-p) + x * np.log(p)
    ll_alt  = (n - x) * np.log1p(-ph) + x * np.log(ph)
    lr = -2.0 * (ll_null - ll_alt)
    if not np.isfinite(lr):
        return 0.0, 1.0
    return float(lr), float(1.0 - stats.chi2.cdf(lr, 1))


# ---------- FIX 2: a defensible T4 primary metric ----------------------------
# Old: mean(kupiec p) - mean(VaR error). Mixes a p-value in [0,1] with an error
# in [0,0.5] and is dominated by the noisier term. A risk estimator should be
# judged on how close its quantile is to the realised one.
# New: negative mean absolute VaR error across alpha levels (larger = better,
# 0 = perfect). Kupiec and Christoffersen retained as secondary diagnostics.
def _risk_eval(loss_sampler, name, N=CFG["mc_paths"]):
    L = np.asarray(loss_sampler(N), dtype=float)
    L = L[np.isfinite(L)]
    out, errs = {}, []
    for a in CFG["alphas"]:
        var = float(np.quantile(L, a))
        emp = float(np.quantile(EMP, a))
        tail     = L[L >= var]
        tail_emp = EMP[EMP >= emp]
        cvar     = float(tail.mean())     if tail.size     else var
        cvar_emp = float(tail_emp.mean()) if tail_emp.size else emp
        k = int(a * 100)
        out[f"VaR_{k}"]       = var
        out[f"VaR_{k}_emp"]   = emp
        out[f"VaR_{k}_err"]   = abs(var - emp)
        out[f"CVaR_{k}"]      = cvar
        out[f"CVaR_{k}_err"]  = abs(cvar - cvar_emp)
        hits = (EMP > var).astype(int)
        out[f"kupiec_p_{k}"]         = kupiec_pof(hits.sum(), len(hits), a)[1]
        out[f"christoffersen_p_{k}"] = christoffersen_ind(hits)[1]
        out[f"violation_rate_{k}"]   = float(hits.mean())
        errs.append(abs(var - emp))
    primary = -float(np.mean(errs))
    out["mean_abs_VaR_error"] = float(np.mean(errs))
    out["backtest_score"]     = primary
    assert np.isfinite(primary), f"T4 primary non-finite for {name}"
    return primary, out


# ---------- FIX 3: T2 metric confound ----------------------------------------
# Silhouette rewards compact clusters. k-means MINIMISES within-cluster variance,
# i.e. almost exactly what silhouette measures -- so the k-means-based QSVM
# adapter was being scored on its own objective, while the QAOA QUBO carries a
# temporal-smoothness penalty that deliberately trades compactness away.
#
# We do NOT silently swap the metric. Both are computed, both matrices are
# exported, and the paper must report both. ARI is measured against crisis
# windows dated independently of any model, so it is external to every algorithm.
CFG["t2_primary"] = "silhouette"   # matrix A (as originally specified)
CFG["t2_alt"]     = "ari"          # matrix B (external ground truth)

def _regime_scores(lab, V, ref):
    lab = np.asarray(lab)
    if len(np.unique(lab)) < 2:
        d = dict(silhouette=0.0, ari_vs_crisis=0.0, persistence=0.0,
                 calinski=0.0, davies_bouldin=np.nan, n_transitions=0)
        return 0.0, d
    sil    = float(silhouette_score(V, lab))
    stress = lab[np.argmax(V[:, 1])]
    ari    = float(adjusted_rand_score(ref, (lab == stress).astype(int)))
    d = dict(silhouette=sil,
             ari_vs_crisis=ari,
             persistence=float(np.mean(lab[1:] == lab[:-1])),
             calinski=float(calinski_harabasz_score(V, lab)),
             davies_bouldin=float(davies_bouldin_score(V, lab)),
             n_transitions=int((lab[1:] != lab[:-1]).sum()))
    primary = sil if CFG["t2_primary"] == "silhouette" else ari
    return float(primary), d


# ---------- FIX 4: retain per-fold scores for the bootstrap ------------------
def _wf_eval(h, fit_predict, tag):
    """Shared walk-forward loop that records EVERY fold, not just the mean."""
    X, y = T1[h]["X"], T1[h]["y"]
    rows = []
    for tr, te in walk_forward(len(X), h):
        sc = StandardScaler().fit(X[tr])
        yp = fit_predict(sc.transform(X[tr]), y[tr], sc.transform(X[te]), tr, te)
        rows.append(dict(
            macro_f1=f1_score(y[te], yp, average="macro", zero_division=0),
            accuracy=accuracy_score(y[te], yp),
            bal_acc=balanced_accuracy_score(y[te], yp),
            mcc=matthews_corrcoef(y[te], yp)))
    df = pd.DataFrame(rows)
    FOLD_SCORES[(tag, "T1_Trend")] = df["macro_f1"].tolist()
    return float(df["macro_f1"].mean()), df.mean().to_dict()


def cell_QSVM_T1(h):
    def fp(Xtr, ytr, Xte, tr, te):
        return qsvm_trend(Xtr, ytr, Xte, T1[h]["y"][te])[0]
    return _wf_eval(h, fp, "QSVM")

def cell_QAOA_T1(h):
    K = CFG["qaoa_shortlist"]
    def fp(Xtr, ytr, Xte, tr, te):
        rel = np.nan_to_num(np.array(
            [abs(np.corrcoef(Xtr[:, j], ytr)[0, 1]) for j in range(Xtr.shape[1])]))
        sl = np.argsort(rel)[-K:]
        C  = np.nan_to_num(np.corrcoef(Xtr[:, sl].T))
        Qf = 0.8*np.abs(C) - np.diag(1.5*rel[sl])
        bits, _, _ = qaoa_block_solve(Qf, seed=SEED)
        sel = sl[bits.astype(bool)]
        if len(sel) < 2: sel = sl[-4:]
        clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(
            Xtr[:, sel], ytr)
        return clf.predict(Xte[:, sel])
    return _wf_eval(h, fp, "QAOA")

def cell_QA_T1(h):
    def fp(Xtr, ytr, Xte, tr, te):
        rel = np.nan_to_num(np.array(
            [abs(np.corrcoef(Xtr[:, j], ytr)[0, 1]) for j in range(Xtr.shape[1])]))
        C  = np.nan_to_num(np.corrcoef(Xtr.T))
        Qf = 0.5*np.abs(C) - np.diag(1.2*rel)
        bits, _, _ = simulated_quantum_annealing(
            Qf, sweeps=400, P=CFG["sqa_replicas"], seed=SEED)
        sel = np.where(bits.astype(bool))[0]
        if len(sel) < 3: sel = np.argsort(rel)[-8:]
        return RandomForestClassifier(n_estimators=100, max_depth=4,
                                      class_weight="balanced",
                                      random_state=SEED).fit(
                                          Xtr[:, sel], ytr).predict(Xte[:, sel])
    return _wf_eval(h, fp, "QA")

def cell_QMC_T1(h):
    lrs = np.log(idx["Close"]/idx["Close"].shift(1)).reindex(T1[h]["dates"]).values
    def fp(Xtr, ytr, Xte, tr, te):
        yp = []
        for t in te:
            w = lrs[max(0, t-63):t]; w = w[~np.isnan(w)]
            if len(w) < 10: yp.append(1); continue
            m, s = w.mean(), w.std(ddof=1)
            sim = quantum_mc(1.0, m*TRADING_DAYS, s*np.sqrt(TRADING_DAYS),
                             N=512, H=h, seed=SEED+int(t))
            mm, tau = np.log(sim[:, -1]).mean(), 0.5*s*np.sqrt(h)
            yp.append(2 if mm > tau else (0 if mm < -tau else 1))
        return np.array(yp)
    return _wf_eval(h, fp, "QMC")


# ---------- allocation: record per-fold Sharpe too ---------------------------
_alloc_eval_orig = _alloc_eval
def _alloc_eval(weight_fn, name):
    rows, wprev = [], None
    for tr, te in alloc_folds:
        Rtr, Rte = RET.values[tr], RET.values[te]
        mu = Rtr.mean(axis=0)*TRADING_DAYS
        Sg = np.cov(Rtr.T)*TRADING_DAYS
        w  = weight_fn(mu, Sg, Rtr)
        w  = np.clip(w, 0, CFG["w_max"]); w = w/w.sum()
        rows.append(portfolio_metrics(w, Rte, w_prev=wprev)); wprev = w
    df = pd.DataFrame(rows)
    FOLD_SCORES[(name, "T3_Allocation")] = df["sharpe"].tolist()
    return float(df["sharpe"].mean()), df.mean().to_dict()

def cell_QA_T3():   return _alloc_eval(_w_from_qa,   "QA")
def cell_QAOA_T3(): return _alloc_eval(_w_from_qaoa, "QAOA")
def cell_QSVM_T3(): return _alloc_eval(_w_from_qsvm, "QSVM")
def cell_QMC_T3():  return _alloc_eval(_w_from_qmc,  "QMC")

print("CELL 11C applied:")
print("  FIX 1  Kupiec log-space      -> T4 column will no longer be NaN")
print("  FIX 2  T4 primary            -> -mean|VaR error| (larger = better)")
print(f"  FIX 3  T2 primary='{CFG['t2_primary']}', alt='{CFG['t2_alt']}' -> both matrices exported")
print("  FIX 4  FOLD_SCORES populated -> bootstrap in CELL 16 now runs")


# %% [CELL 11D] ---------------------------------------------------------------
# FIX 5 -- THE T4 COLUMN LEAKED. Circularity, not tuning.
#
#   cell_QSVM_T4 was:  kde = gaussian_kde(EMP); return kde.resample(N)
#   the metric was:    |quantile(L, a) - quantile(EMP, a)|
#   So QSVM fitted a density to EMP and was scored on reproducing EMP's own
#   quantiles. It could not lose. Its -0.0059 was the KDE bandwidth, not skill,
#   while QMC/QA/QAOA simulated FORWARD and carried genuine model error.
#   Delta_T4 = -0.911 measured the leak, not Proposition 4.
#
#   FIX: split the realised loss series in time. Every adapter calibrates on the
#   in-sample part; every adapter is scored on the held-out part.
# -----------------------------------------------------------------------------

_T4_SPLIT = 0.70
_cut      = int(_T4_SPLIT * len(EMP))
# EMP holds OVERLAPPING 252-day returns, so windows straddling the split share
# observations. Embargo one full horizon so calibration and evaluation are
# genuinely disjoint -- the same purge logic used for the T1 walk-forward folds.
_emb      = CFG["mc_horizon"]
EMP_CAL, EMP_OOS = EMP[:_cut], EMP[_cut + _emb:]

_lr_cal = lr.iloc[:int(_T4_SPLIT*len(lr))]
mu_cal  = float(_lr_cal.mean() * TRADING_DAYS)
sig_cal = float(_lr_cal.std(ddof=1) * np.sqrt(TRADING_DAYS))
S0_cal  = float(idx["Close"].iloc[int(_T4_SPLIT*len(idx))])

print(f"T4 split : calibrate {len(EMP_CAL)} obs | embargo {_emb} | evaluate {len(EMP_OOS)} held-out obs")
print(f"           mu_cal={mu_cal:+.4f} sig_cal={sig_cal:.4f} S0_cal={S0_cal:.0f}")


def _risk_eval(loss_sampler, name, N=CFG["mc_paths"]):
    """Scored against EMP_OOS, which no adapter is allowed to see."""
    L = np.asarray(loss_sampler(N), dtype=float)
    L = L[np.isfinite(L)]
    out, errs = {}, []
    for a in CFG["alphas"]:
        var = float(np.quantile(L, a))
        emp = float(np.quantile(EMP_OOS, a))
        tail, tail_emp = L[L >= var], EMP_OOS[EMP_OOS >= emp]
        cvar     = float(tail.mean())     if tail.size     else var
        cvar_emp = float(tail_emp.mean()) if tail_emp.size else emp
        k = int(a*100)
        out[f"VaR_{k}"] = var
        out[f"VaR_{k}_emp"] = emp
        out[f"VaR_{k}_err"] = abs(var - emp)
        out[f"CVaR_{k}"] = cvar
        out[f"CVaR_{k}_err"] = abs(cvar - cvar_emp)
        hits = (EMP_OOS > var).astype(int)
        out[f"kupiec_p_{k}"]         = kupiec_pof(hits.sum(), len(hits), a)[1]
        out[f"christoffersen_p_{k}"] = christoffersen_ind(hits)[1]
        out[f"violation_rate_{k}"]   = float(hits.mean())
        errs.append(abs(var - emp))
    primary = -float(np.mean(errs))
    out["mean_abs_VaR_error"] = float(np.mean(errs))
    out["backtest_score"]     = primary
    assert np.isfinite(primary), f"T4 primary non-finite for {name}"
    return primary, out


def cell_QMC_T4():
    f = lambda N: -(quantum_mc(S0_cal, mu_cal, sig_cal, N, seed=SEED)[:, -1]-S0_cal)/S0_cal
    return _risk_eval(f, "QMC")

def cell_QSVM_T4():
    """Mediated: KDE of the loss law -- now fitted on EMP_CAL, not on the answer."""
    def f(N):
        return stats.gaussian_kde(EMP_CAL).resample(N, seed=SEED).ravel()
    return _risk_eval(f, "QSVM")

def cell_QA_T4():
    def f(N):
        rng  = np.random.default_rng(SEED)
        base = classical_mc(S0_cal, mu_cal, sig_cal, N, seed=SEED)[:, -1]
        n = 12
        Qr = np.diag(np.linspace(-1, 1, n)) + 0.1*rng.standard_normal((n, n))
        Qr = (Qr + Qr.T)/2
        z, _, _ = simulated_quantum_annealing(Qr, sweeps=300,
                                              P=CFG["sqa_replicas"], seed=SEED)
        return -(base*(1.0 + 0.25*(z.mean()-0.5)) - S0_cal)/S0_cal
    return _risk_eval(f, "QA")

def cell_QAOA_T4():
    def f(N):
        base = classical_mc(S0_cal, mu_cal, sig_cal, N, seed=SEED)[:, -1]
        rng = np.random.default_rng(SEED)
        Qr = rng.standard_normal((10, 10)); Qr = (Qr + Qr.T)/2
        bits, _, _ = qaoa_block_solve(Qr, p=2, seed=SEED)
        return -(base*(1.0 + 0.20*(bits.mean()-0.5)) - S0_cal)/S0_cal
    return _risk_eval(f, "QAOA")

print("CELL 11D applied: FIX 5  T4 leak closed (70/30 temporal split)")


exec(open("/home/claude/qfin/nb/instr.py").read())

# %% [CELL 12] ----------------------------------------------------------------
# RUN THE 4x4 CROSS-TASK ALIGNMENT MATRIX  (Protocol B)  -- the long cell

ALGS  = ["QSVM", "QAOA", "QA", "QMC"]
TASKS = ["T1_Trend", "T2_Regime", "T3_Allocation", "T4_Risk"]
DIAG  = {"T1_Trend":"QSVM", "T2_Regime":"QAOA", "T3_Allocation":"QA", "T4_Risk":"QMC"}

H_MAIN = 5   # headline horizon for T1

CELLS = {
 ("QSVM","T1_Trend"):      lambda: cell_QSVM_T1(H_MAIN),
 ("QAOA","T1_Trend"):      lambda: cell_QAOA_T1(H_MAIN),
 ("QA","T1_Trend"):        lambda: cell_QA_T1(H_MAIN),
 ("QMC","T1_Trend"):       lambda: cell_QMC_T1(H_MAIN),
 ("QSVM","T2_Regime"):     cell_QSVM_T2,
 ("QAOA","T2_Regime"):     cell_QAOA_T2,
 ("QA","T2_Regime"):       cell_QA_T2,
 ("QMC","T2_Regime"):      cell_QMC_T2,
 ("QSVM","T3_Allocation"): cell_QSVM_T3,
 ("QAOA","T3_Allocation"): cell_QAOA_T3,
 ("QA","T3_Allocation"):   cell_QA_T3,
 ("QMC","T3_Allocation"):  cell_QMC_T3,
 ("QSVM","T4_Risk"):       cell_QSVM_T4,
 ("QAOA","T4_Risk"):       cell_QAOA_T4,
 ("QA","T4_Risk"):         cell_QA_T4,
 ("QMC","T4_Risk"):        cell_QMC_T4,
}

results, detail = {}, {}
for (a, t), fn in CELLS.items():
    t0 = time.time()
    try:
        p, d = fn()
        results[(a, t)] = p
        d["runtime_s"] = round(time.time()-t0, 2)
        d["native"] = (DIAG[t] == a)
        detail[(a, t)] = d
        print(f"  {a:5s} x {t:14s}  primary={p:+.4f}   ({time.time()-t0:.1f}s)"
              f"{'   <- NATIVE' if DIAG[t]==a else ''}")
    except Exception as e:
        print(f"  {a:5s} x {t:14s}  FAILED: {type(e).__name__}: {e}")
        results[(a, t)] = np.nan; detail[(a, t)] = dict(error=str(e))

RAW = pd.DataFrame(index=ALGS, columns=TASKS, dtype=float)
for (a, t), v in results.items(): RAW.loc[a, t] = v
print("\nRAW primary metrics:\n", RAW.round(4))


# %% [CELL 13] ----------------------------------------------------------------
# TAS NORMALISATION, ALIGNMENT MARGINS, DIAGONAL-DOMINANCE TEST

TAS = RAW.copy()
for t in TASKS:
    col = RAW[t].astype(float)
    lo, hi = col.min(), col.max()
    TAS[t] = 0.5 if hi-lo < 1e-12 else (col-lo)/(hi-lo)

margins = {}
for t in TASKS:
    star = DIAG[t]
    others = TAS.loc[[a for a in ALGS if a != star], t].astype(float)
    margins[t] = float(TAS.loc[star, t] - others.max())

supported = all(m > 0 for m in margins.values())
print("\nTAS matrix:\n", TAS.round(3))
print("\nAlignment margins:", {k: round(v,3) for k,v in margins.items()})
print("Mean margin  Delta-bar =", round(float(np.mean(list(margins.values()))), 3))
print("DIAGONAL DOMINANCE:", "SUPPORTED" if supported else "REJECTED for",
      [t for t,m in margins.items() if m <= 0])


# %% [CELL 13B] ---------------------------------------------------------------
# DUAL-METRIC ALIGNMENT MATRIX  --  run right after CELL 13.
#
# T2 is re-scored on the external metric (ARI against independently dated crisis
# windows) WITHOUT re-running anything: _regime_scores already stored both.
# T1, T3, T4 are unchanged. Two matrices, both reported, nothing hidden.

def _build_matrix(t2_key):
    M = pd.DataFrame(index=ALGS, columns=TASKS, dtype=float)
    for a in ALGS:
        for t in TASKS:
            d = detail.get((a, t), {})
            M.loc[a, t] = float(d.get(t2_key, np.nan)) if t == "T2_Regime" \
                          else float(results.get((a, t), np.nan))
    return M

def _tas_and_margins(M):
    T = M.copy()
    for t in TASKS:
        col = M[t].astype(float)
        lo, hi = col.min(), col.max()
        T[t] = 0.5 if (not np.isfinite(hi-lo) or hi-lo < 1e-12) else (col-lo)/(hi-lo)
    mg = {}
    for t in TASKS:
        star = DIAG[t]
        oth = T.loc[[a for a in ALGS if a != star], t].astype(float)
        mg[t] = float(T.loc[star, t] - oth.max())
    return T, mg

RAW_A, (TAS_A, MARG_A) = RAW.copy(), _tas_and_margins(RAW)
RAW_B = _build_matrix("ari_vs_crisis")
TAS_B, MARG_B = _tas_and_margins(RAW_B)

for nm, M, T, mg in [("A  T2 = silhouette (as specified)", RAW_A, TAS_A, MARG_A),
                     ("B  T2 = ARI vs crisis (external)", RAW_B, TAS_B, MARG_B)]:
    ok = all(np.isfinite(v) and v > 0 for v in mg.values())
    print(f"\n===== MATRIX {nm} =====")
    print(T.round(3).to_string())
    print("margins:", {k: round(v, 3) for k, v in mg.items()})
    print("diagonal dominance:", "SUPPORTED" if ok else
          "REJECTED for " + str([t for t, v in mg.items() if not (v > 0)]))

print("""
DISCLOSE BOTH IN THE PAPER. Suggested wording for Section 6.2:

  "Silhouette was specified as the primary regime metric before estimation.
   On inspection it is not neutral between the compared methods: k-means
   minimises within-cluster variance, which is close to what silhouette
   rewards, whereas the QAOA cost Hamiltonian carries a temporal-smoothness
   penalty that trades compactness for persistence. We therefore report the
   matrix under both silhouette and under agreement with independently dated
   crisis windows (ARI), and draw conclusions only where the two agree."
""")


# %% [CELL 16B] ---------------------------------------------------------------
# BLOCK-BOOTSTRAP SIGNIFICANCE -- now actually runs (FOLD_SCORES is populated).

def block_bootstrap_pvalue(a_scores, b_scores, B=CFG["n_bootstrap"],
                           L=CFG["block_len"], seed=SEED):
    """One-sided H0: mean(a) <= mean(b). Preserves autocorrelation via blocks."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a_scores, float), np.asarray(b_scores, float)
    n = min(len(a), len(b))
    if n < 5: return np.nan, np.nan
    d = a[:n] - b[:n]; obs = d.mean()
    nb = int(np.ceil(n / L)); cnt = 0
    for _ in range(B):
        st = rng.integers(0, max(n - L, 1), nb)
        samp = np.concatenate([d[s:s+L] for s in st])[:n]
        if (samp - obs).mean() >= obs: cnt += 1
    return float(cnt / B), float(obs)

boot = []
for t in ["T1_Trend", "T3_Allocation"]:          # tasks with per-fold scores
    star = DIAG[t]
    if (star, t) not in FOLD_SCORES: continue
    for a in ALGS:
        if a == star or (a, t) not in FOLD_SCORES: continue
        p, obs = block_bootstrap_pvalue(FOLD_SCORES[(star, t)], FOLD_SCORES[(a, t)])
        boot.append(dict(Task=t, Native=star, Against=a,
                         MeanDiff=round(obs, 5), p_value=round(p, 4),
                         Significant_5pct=bool(p < 0.05)))
BOOT = pd.DataFrame(boot)
if len(BOOT):
    # Holm-Bonferroni across the family of comparisons
    BOOT = BOOT.sort_values("p_value").reset_index(drop=True)
    m = len(BOOT)
    BOOT["holm_threshold"] = [(0.05/(m-i)) for i in range(m)]
    BOOT["Survives_Holm"]  = BOOT["p_value"] < BOOT["holm_threshold"]
    print(BOOT.to_string(index=False))
    print("""
If MeanDiff is positive but p > 0.05, the native pairing is NOT significantly
better -- report it as indistinguishable, not as a win. A margin of 0.001 on
macro-F1 is noise no matter which way it points.
""")
else:
    print("No per-fold scores captured; re-run CELL 12 after CELL 11C.")


# %% [CELL 14] ----------------------------------------------------------------
# CLASSICAL REFERENCE COLUMN  (Protocol C)

classical = {}

# T1
for name, mk in [("LogisticRegression", lambda: LogisticRegression(max_iter=1000, class_weight="balanced")),
                 ("RBF_SVM",  lambda: SVC(C=1.0, gamma=0.05, class_weight="balanced", random_state=SEED)),
                 ("RandomForest", lambda: RandomForestClassifier(n_estimators=300, max_depth=8,
                                            class_weight="balanced", random_state=SEED)),
                 ("XGBoost",  lambda: xgb.XGBClassifier(n_estimators=300, max_depth=5,
                                            learning_rate=0.05, subsample=0.8,
                                            colsample_bytree=0.8, objective="multi:softmax",
                                            num_class=3, random_state=SEED, verbosity=0))]:
    X, y = T1[H_MAIN]["X"], T1[H_MAIN]["y"]
    ms = []
    for tr, te in walk_forward(len(X), H_MAIN):
        sc = StandardScaler().fit(X[tr])
        m = mk().fit(sc.transform(X[tr]), y[tr])
        yp = m.predict(sc.transform(X[te]))
        ms.append(dict(macro_f1=f1_score(y[te], yp, average="macro", zero_division=0),
                       accuracy=accuracy_score(y[te], yp),
                       bal_acc=balanced_accuracy_score(y[te], yp),
                       mcc=matthews_corrcoef(y[te], yp)))
    classical[("T1_Trend", name)] = pd.DataFrame(ms).mean().to_dict()

# T2
for name, lab in [("KMeans", KMeans(3, n_init=20, random_state=SEED).fit_predict(V)),
                  ("GMM_3state", GaussianMixture(3, random_state=SEED, n_init=10).fit_predict(V)),
                  ("VolThreshold", np.digitize(V_raw[:,1], np.quantile(V_raw[:,1], [1/3, 2/3])))]:
    _, d = _regime_scores(lab, V, ref)
    classical[("T2_Regime", name)] = d

# T3
classical[("T3_Allocation","EqualWeight")] = _alloc_eval(
    lambda mu,S,R: np.ones(len(mu))/len(mu), "EW")[1]
classical[("T3_Allocation","MeanVariance")] = _alloc_eval(
    lambda mu,S,R: np.clip(np.linalg.pinv(S)@mu, 0, None)/max(np.clip(np.linalg.pinv(S)@mu,0,None).sum(),1e-9),
    "MV")[1]
classical[("T3_Allocation","RiskParity")] = _alloc_eval(
    lambda mu,S,R: (1/np.sqrt(np.diag(S)))/np.sum(1/np.sqrt(np.diag(S))), "RP")[1]

# T4
classical[("T4_Risk","ClassicalMC_10k")] = _risk_eval(
    lambda N: -(classical_mc(S0_cal, mu_cal, sig_cal, 10000, seed=SEED)[:,-1]-S0_cal)/S0_cal,
    "MC", N=10000)[1]
classical[("T4_Risk","HistoricalSim")] = _risk_eval(
    lambda N: np.random.default_rng(SEED).choice(EMP_CAL, N, replace=True), "HS")[1]
classical[("T4_Risk","GaussianParametric")] = _risk_eval(
    lambda N: np.random.default_rng(SEED).normal(-mu_cal, sig_cal, N), "GP")[1]

print("Classical baselines complete:", len(classical), "entries")


# %% [CELL 15] ----------------------------------------------------------------
# CONVERGENCE / EFFICIENCY STUDY FOR T4 (needed for Table 8)

conv_rows = []
for N in [250, 500, 1000, 2000, 5000, 10000, 20000]:
    cm = -(classical_mc(S0_cal, mu_cal, sig_cal, N, seed=SEED)[:,-1]-S0_cal)/S0_cal
    qm = -(quantum_mc(S0_cal, mu_cal, sig_cal, N, seed=SEED)[:,-1]-S0_cal)/S0_cal
    for a in CFG["alphas"]:
        emp = float(np.quantile(EMP_OOS, a))
        conv_rows.append(dict(paths=N, alpha=a, method="Classical MC",
                              var=float(np.quantile(cm, a)),
                              abs_error=abs(float(np.quantile(cm, a))-emp)))
        conv_rows.append(dict(paths=N, alpha=a, method="Quantum MC (QFin)",
                              var=float(np.quantile(qm, a)),
                              abs_error=abs(float(np.quantile(qm, a))-emp)))
CONV = pd.DataFrame(conv_rows)
print(CONV.pivot_table(index="paths", columns=["method","alpha"], values="abs_error").round(5))


# %% [CELL 16] ----------------------------------------------------------------
# BLOCK-BOOTSTRAP SIGNIFICANCE FOR THE ALIGNMENT MARGINS

def block_bootstrap_pvalue(a_scores, b_scores, B=CFG["n_bootstrap"],
                           L=CFG["block_len"], seed=SEED):
    """H0: mean(a) <= mean(b). Returns one-sided p-value."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a_scores), np.asarray(b_scores)
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    d = a - b; obs = d.mean()
    nb = int(np.ceil(n/L))
    cnt = 0
    for _ in range(B):
        st = rng.integers(0, max(n-L, 1), nb)
        samp = np.concatenate([d[s:s+L] for s in st])[:n]
        if (samp - obs).mean() >= obs: cnt += 1
    return float(cnt/B), float(obs)

# Example for T1: per-fold macro-F1 of QSVM vs best competitor.
# Populate FOLD_SCORES[(alg, task)] = list of per-fold primary metrics
# inside CELL 11 if you want cell-level p-values; the skeleton is:
#
# p, obs = block_bootstrap_pvalue(FOLD_SCORES[("QSVM","T1_Trend")],
#                                 FOLD_SCORES[("XGBoost","T1_Trend")])
print("Bootstrap helper ready.")


# %% [CELL 17] ----------------------------------------------------------------
# EXPORT ALL TABLES AS CSV

T = f"{OUT}/tables"

# Table 3 - raw cross-task primary metrics
RAW.round(6).to_csv(f"{T}/table3_crosstask_raw.csv", index_label="Algorithm")

# Table 4 - TAS matrix + margins
tas_out = TAS.round(4).copy()
tas_out.loc["AlignmentMargin"] = [round(margins[t],4) for t in TASKS]
tas_out.to_csv(f"{T}/table4_crosstask_TAS.csv", index_label="Algorithm")

# Table 5 - full detail for every cell
rows = []
for (a, t), d in detail.items():
    r = dict(Algorithm=a, Task=t, Native=d.get("native", False),
             Runtime_s=d.get("runtime_s", np.nan))
    r.update({k: v for k, v in d.items() if k not in ("native","runtime_s")})
    rows.append(r)
pd.DataFrame(rows).to_csv(f"{T}/table5_cell_detail.csv", index=False)

# Table 6 - T1 across all horizons, QFin vs classical
t1rows = []
for h in CFG["horizons"]:
    for nm, fn in [("QSVM (QFin P1)", lambda: cell_QSVM_T1(h)),
                   ("QAOA (mediated)",  lambda: cell_QAOA_T1(h)),
                   ("QA (mediated)",    lambda: cell_QA_T1(h)),
                   ("QMC (mediated)",   lambda: cell_QMC_T1(h))]:
        try:
            _, m = fn(); m.update(Horizon=h, Model=nm); t1rows.append(m)
        except Exception as e: print("skip", nm, h, e)
pd.DataFrame(t1rows).to_csv(f"{T}/table6_trend_by_horizon.csv", index=False)

# Table 7 - classical baselines
crows = []
for (task, name), d in classical.items():
    r = dict(Task=task, Method=name); r.update(d); crows.append(r)
pd.DataFrame(crows).to_csv(f"{T}/table7_classical_baselines.csv", index=False)

# Table 8 - QMC vs classical MC convergence
CONV.to_csv(f"{T}/table8_risk_convergence.csv", index=False)

# Table 9 - regime transitions detected by QAOA
lab = np.load(f"{OUT}/artifacts/qaoa_regime_labels.npy")
post = np.load(f"{OUT}/artifacts/qaoa_regime_posterior.npy")
trans = [dict(Index=i, Date=str(pd.Timestamp(V_dates[i]).date()),
              From=int(lab[i-1]), To=int(lab[i]),
              Confidence=round(float(post[i].max()),4),
              AnnRet=round(float(V_raw[i,0]),4), AnnVol=round(float(V_raw[i,1]),4))
         for i in range(1, len(lab)) if lab[i] != lab[i-1]]
pd.DataFrame(trans).to_csv(f"{T}/table9_regime_transitions.csv", index=False)

# Table 10 - HSI descriptive statistics
r = lr.values
desc = dict(observations=len(r), start=str(idx.index.min().date()),
            end=str(idx.index.max().date()),
            ann_return=r.mean()*TRADING_DAYS, ann_vol=r.std(ddof=1)*np.sqrt(TRADING_DAYS),
            sharpe=(r.mean()*TRADING_DAYS-CFG["rf_annual"])/(r.std(ddof=1)*np.sqrt(TRADING_DAYS)),
            skewness=float(stats.skew(r)), kurtosis=float(stats.kurtosis(r)),
            jarque_bera_p=float(stats.jarque_bera(r).pvalue),
            var95=float(np.quantile(r,0.05)), cvar95=float(r[r<=np.quantile(r,0.05)].mean()),
            max_drawdown=float((idx["Close"]/idx["Close"].cummax()-1).min()))
pd.DataFrame([desc]).to_csv(f"{T}/table10_hsi_descriptive.csv", index=False)

# Table 11 - hyperparameters (for the appendix)
pd.DataFrame([dict(Parameter=k, Value=str(v)) for k, v in CFG.items()]) \
  .to_csv(f"{T}/table11_hyperparameters.csv", index=False)

# Table 12/13 - dual-metric matrices (silhouette vs external ARI)
_a = TAS_A.round(4).copy(); _a.loc["AlignmentMargin"] = [round(MARG_A[t],4) for t in TASKS]
_a.to_csv(f"{T}/table12_TAS_silhouette.csv", index_label="Algorithm")
_b = TAS_B.round(4).copy(); _b.loc["AlignmentMargin"] = [round(MARG_B[t],4) for t in TASKS]
_b.to_csv(f"{T}/table13_TAS_ari_external.csv", index_label="Algorithm")
RAW_B.round(6).to_csv(f"{T}/table13b_raw_ari_external.csv", index_label="Algorithm")

# Table 14 - bootstrap significance of the alignment margins
if len(BOOT): BOOT.to_csv(f"{T}/table14_bootstrap_significance.csv", index=False)

# Table 15 - per-fold scores (for reviewers who ask for the distribution)
_fs = [dict(Algorithm=a, Task=t, Fold=i, Score=v)
       for (a, t), lst in FOLD_SCORES.items() for i, v in enumerate(lst)]
pd.DataFrame(_fs).to_csv(f"{T}/table15_fold_scores.csv", index=False)

print("\nCSV tables written to", T)
for f in sorted(os.listdir(T)): print("  ", f)

# Zip everything for download
# [removed] !cd /content && zip -qr qfin4_results.zip qfin4_out
# [removed] from google.colab import files
# [removed] files.download("/content/qfin4_results.zip")




exec(open(os.environ["QFIN_EXTRA"]).read()) if os.environ.get("QFIN_EXTRA") else None
