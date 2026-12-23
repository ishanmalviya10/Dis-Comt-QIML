import os, pickle
exec(open("/home/claude/qfin/nb/pipeline_setup.py").read())

def rqmc_plain(S0, mu, sigma, N, H=CFG["mc_horizon"], nu=CFG["student_nu"], seed=SEED):
    """Scrambled Sobol' + antithetic pairs, no tail stratification (every point weight 1/N)."""
    m = int(np.ceil(np.log2(max(N // 2, 2))))
    U = qmc.Sobol(d=H, scramble=True, seed=seed).random_base2(m)[: N // 2]
    U = np.clip(U, 1e-10, 1 - 1e-10)
    Z = stats.t.ppf(U, nu) / np.sqrt(nu / (nu - 2))
    Z = np.vstack([Z, -Z])
    dt = 1.0 / TRADING_DAYS
    incr = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    return S0 * np.exp(np.cumsum(incr, axis=1))

rows = []
for N in [250, 500, 1000, 2000, 5000, 10000, 20000]:
    for k in range(10):
        sd = SEED + k
        L_cmc = -(classical_mc(S0_cal, mu_cal, sig_cal, N, nu=CFG["student_nu"], seed=sd)[:, -1] - S0_cal) / S0_cal
        L_cmc_g = -(classical_mc(S0_cal, mu_cal, sig_cal, N, seed=sd)[:, -1] - S0_cal) / S0_cal
        L_orig = -(quantum_mc(S0_cal, mu_cal, sig_cal, N, seed=sd)[:, -1] - S0_cal) / S0_cal
        L_fix = -(rqmc_plain(S0_cal, mu_cal, sig_cal, N, seed=sd)[:, -1] - S0_cal) / S0_cal
        for nm, L in [("MC_t", L_cmc), ("MC_gauss", L_cmc_g), ("RQMC_strat", L_orig), ("RQMC_plain", L_fix)]:
            for a in CFG["alphas"]:
                rows.append(dict(N=N, seed=k, method=nm, alpha=a, var=float(np.quantile(L, a)),
                                 emp=float(np.quantile(EMP_OOS, a))))
df = pd.DataFrame(rows); df["err"] = (df["var"] - df["emp"]).abs()
# reference "true" model quantile from a very large plain MC under the same t model
big = -(classical_mc(S0_cal, mu_cal, sig_cal, 400000, nu=CFG["student_nu"], seed=1)[:, -1] - S0_cal) / S0_cal
ref = {a: float(np.quantile(big, a)) for a in CFG["alphas"]}
df["model_ref"] = df["alpha"].map(ref); df["sampling_err"] = (df["var"] - df["model_ref"]).abs()
df.to_csv("/home/claude/qfin/rerun/t4_rqmc.csv", index=False)
print(ref)
print(df.groupby(["method", "alpha", "N"])[["var", "err", "sampling_err"]].agg(["mean", "std"]).round(4).to_string())
# headline at N=5000, seed 0, as in the T4 column
for nm, f in [("RQMC_plain", lambda N: -(rqmc_plain(S0_cal, mu_cal, sig_cal, N, seed=SEED)[:, -1] - S0_cal) / S0_cal),
              ("RQMC_strat", lambda N: -(quantum_mc(S0_cal, mu_cal, sig_cal, N, seed=SEED)[:, -1] - S0_cal) / S0_cal)]:
    p, o = _risk_eval(f, nm)
    print(nm, round(p, 4), {k: round(v, 4) for k, v in o.items() if "VaR" in k or "kupiec" in k})
