"""T3 robustness experiments, run on top of the original notebook code.
MODE (env): base | qa_seeds | qa_budget | sa | matched | windows
Each mode writes a pickle with per-fold metrics, daily out-of-sample returns and run time."""
import os, time, pickle
exec(open("/home/claude/qfin/nb/pipeline_setup.py").read())

MODE = os.environ["MODE"]
OUTP = os.environ.get("EXP_OUT", "/home/claude/qfin/rerun/t3")
os.makedirs(OUTP, exist_ok=True)


def eval_alloc(weight_fn, folds=None):
    """Same steps as the notebook's _alloc_eval, but also keeps daily returns."""
    folds = alloc_folds if folds is None else folds
    rows, daily, wts, wprev = [], [], [], None
    t0 = time.time()
    for tr, te in folds:
        Rtr, Rte = RET.values[tr], RET.values[te]
        mu = Rtr.mean(axis=0) * TRADING_DAYS
        Sg = np.cov(Rtr.T) * TRADING_DAYS
        w = weight_fn(mu, Sg, Rtr)
        w = np.clip(w, 0, CFG["w_max"]); w = w / w.sum()
        pr = (Rte @ w).copy()
        if wprev is not None:
            pr[0] -= (CFG["tcost_bps"] / 1e4) * np.abs(w - wprev).sum()
        rows.append(portfolio_metrics(w, Rte, w_prev=wprev))
        daily.append(pr); wts.append(w); wprev = w
    sec = time.time() - t0
    df = pd.DataFrame(rows)
    return dict(folds=df, daily=daily, weights=wts, seconds=sec,
                sharpe=float(df["sharpe"].mean()))


def w_ew(mu, S, R): return np.ones(len(mu)) / len(mu)
def w_mv(mu, S, R):
    x = np.clip(np.linalg.pinv(S) @ mu, 0, None); return x / max(x.sum(), 1e-9)
def w_rp(mu, S, R):
    x = 1 / np.sqrt(np.diag(S)); return x / x.sum()


def qa_factory(P, sweeps, seed):
    def f(mu, Sg, Rtr):
        Q, decode, n = portfolio_qubo(mu, Sg)
        z, e, _ = simulated_quantum_annealing(Q, P=P, sweeps=sweeps, seed=seed, track=False)
        return decode(z)
    return f


def classical_sa(Q, restarts=10, sweeps=600, T0=None, T1=None, seed=SEED):
    """Plain simulated annealing (no Trotter replicas), single-bit Metropolis moves,
    geometric temperature schedule, independent restarts; best energy kept."""
    n = Q.shape[0]
    rng = np.random.default_rng(seed)
    Qs = (Q + Q.T) / 2.0
    d = np.abs(Qs).sum(axis=1)
    T0 = float(np.median(d)) if T0 is None else T0
    T1 = CFG["sqa_T"] if T1 is None else T1
    best_z, best_E = None, np.inf
    for r in range(restarts):
        z = rng.integers(0, 2, n).astype(np.int8)
        for s in range(sweeps):
            T = T0 * (T1 / T0) ** (s / max(sweeps - 1, 1))
            for i in rng.permutation(n):
                zi = z[i]; dz = 1 - 2 * zi
                dE = dz * (2 * Qs[i] @ z - 2 * Qs[i, i] * zi + Qs[i, i])
                if dE <= 0 or rng.random() < np.exp(-dE / T):
                    z[i] = 1 - zi
        E = float(z @ Qs @ z)
        if E < best_E: best_E, best_z = E, z.copy()
    return best_z, best_E


def sa_factory(restarts, sweeps, seed=SEED):
    def f(mu, Sg, Rtr):
        Q, decode, n = portfolio_qubo(mu, Sg)
        z, _ = classical_sa(Q, restarts=restarts, sweeps=sweeps, seed=seed)
        return decode(z)
    return f


def qaoa_restarts_factory(R):
    def f(mu, Sg, Rtr):
        old = CFG["qaoa_restarts"]; CFG["qaoa_restarts"] = R
        try: return _w_from_qaoa(mu, Sg, Rtr)
        finally: CFG["qaoa_restarts"] = old
    return f


def rqmc_factory(m):
    def f(mu, Sg, Rtr):
        N = len(mu)
        U = qmc.Sobol(d=N, scramble=True, seed=SEED).random_base2(m)
        U = U / U.sum(axis=1, keepdims=True)
        U = np.clip(U, 0, CFG["w_max"]); U = U / U.sum(axis=1, keepdims=True)
        sh = (U @ mu - CFG["rf_annual"]) / (np.sqrt(np.einsum("ij,jk,ik->i", U, Sg, U)) + 1e-12)
        return U[int(np.argmax(sh))]
    return f


def qsvm_ensemble_factory(n_maps):
    def f(mu, Sg, Rtr):
        N = len(mu); W = []
        for i in range(N):
            s = Rtr[:, i]
            Xl = np.column_stack([s[j:len(s) - 5 + j] for j in range(5)]); yl = s[5:]
            preds = []
            for k in range(n_maps):
                qmap = QuantumFeatureMap(D=64, gamma=0.5, seed=SEED + k).fit(Xl)
                r = Ridge(alpha=1.0).fit(qmap.transform(Xl), yl)
                preds.append(float(r.predict(qmap.transform(Xl[-1:]))[0]))
            W.append(np.mean(preds))
        sc = np.array(W); sc = np.clip(sc - sc.min(), 1e-9, None)
        top = np.argsort(sc)[-CFG["cardinality"]:]
        w = np.zeros(N); w[top] = sc[top]
        return w / w.sum()
    return f


def make_folds(lookback, start):
    folds, i = [], start
    while i + CFG["hold_days"] <= len(RET):
        folds.append((np.arange(i - lookback, i), np.arange(i, i + CFG["hold_days"])))
        i += CFG["hold_days"]
    return folds


res = {}
if MODE == "base":
    for nm, fn in [("EW", w_ew), ("MV", w_mv), ("RP", w_rp), ("QAOA", _w_from_qaoa),
                   ("QSVM", _w_from_qsvm), ("RQMC", _w_from_qmc)]:
        res[nm] = eval_alloc(fn); print(nm, round(res[nm]["sharpe"], 4), round(res[nm]["seconds"], 1), flush=True)
elif MODE == "qa_seeds":
    for k in [int(x) for x in os.environ.get("SEEDS", "0,1,2,3,4").split(",")]:
        res[f"QA_seed{k}"] = eval_alloc(qa_factory(CFG["sqa_replicas"], CFG["sqa_sweeps"], SEED + k))
        print(k, round(res[f"QA_seed{k}"]["sharpe"], 4), round(res[f"QA_seed{k}"]["seconds"], 1), flush=True)
        pickle.dump(res, open(f"{OUTP}/{MODE}{os.environ.get('TAG','')}.pkl", "wb"))
elif MODE == "other_seeds":
    SEED0 = SEED
    for k in range(5):
        globals()["SEED"] = SEED0 + k          # the adapters read the global seed at call time
        for nm, fn in [("QAOA", _w_from_qaoa), ("QSVM", _w_from_qsvm), ("RQMC", _w_from_qmc)]:
            res[f"{nm}_seed{k}"] = eval_alloc(fn)
            print(nm, k, round(res[f"{nm}_seed{k}"]["sharpe"], 4), flush=True)
    globals()["SEED"] = SEED0
elif MODE == "qa_budget":
    for P, sw in [(10, 60), (4, 30), (2, 30), (2, 15)]:
        res[f"QA_P{P}_S{sw}"] = eval_alloc(qa_factory(P, sw, SEED))
        print(P, sw, round(res[f"QA_P{P}_S{sw}"]["sharpe"], 4), round(res[f"QA_P{P}_S{sw}"]["seconds"], 1), flush=True)
        pickle.dump(res, open(f"{OUTP}/{MODE}.pkl", "wb"))
elif MODE == "sa":
    for R, sw in [(10, 600), (2, 30)]:
        res[f"SA_R{R}_S{sw}"] = eval_alloc(sa_factory(R, sw))
        print(R, sw, round(res[f"SA_R{R}_S{sw}"]["sharpe"], 4), round(res[f"SA_R{R}_S{sw}"]["seconds"], 1), flush=True)
        pickle.dump(res, open(f"{OUTP}/{MODE}.pkl", "wb"))
elif MODE == "matched":
    for nm, fn in [("RQMC_m17", rqmc_factory(17)), ("QAOA_R40", qaoa_restarts_factory(40)),
                   ("QSVM_ens64", qsvm_ensemble_factory(64))]:
        res[nm] = eval_alloc(fn); print(nm, round(res[nm]["sharpe"], 4), round(res[nm]["seconds"], 1), flush=True)
        pickle.dump(res, open(f"{OUTP}/{MODE}.pkl", "wb"))
elif MODE == "windows":
    start = 1260
    for lb in [252, 756, 1260]:
        f = make_folds(lb, start)
        for nm, fn in [("MV", w_mv), ("EW", w_ew), ("QA", qa_factory(CFG["sqa_replicas"], CFG["sqa_sweeps"], SEED))]:
            res[(lb, nm)] = eval_alloc(fn, f)
            print(lb, nm, len(f), round(res[(lb, nm)]["sharpe"], 4), round(res[(lb, nm)]["seconds"], 1), flush=True)
            pickle.dump(res, open(f"{OUTP}/{MODE}.pkl", "wb"))

pickle.dump(res, open(f"{OUTP}/{MODE}{os.environ.get('TAG','')}.pkl", "wb"))
print("done", MODE)
