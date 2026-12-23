import os, sys, time, json
exec(open("/home/claude/qfin/nb/pipeline_setup.py").read())
ps = [int(x) for x in os.environ.get("PS","1,2,4,5").split(",")]
rows = []
for p in ps:
    CFG["qaoa_p"] = p
    t0 = time.time()
    lab, post, _, tr = qaoa_regime(V, K=CFG["n_regimes"])
    sec = time.time() - t0
    _, d = _regime_scores(lab, V, ref)
    d.update(p=p, seconds=round(sec, 1), mean_highest_prob=float(post.max(axis=1).mean()),
             max_highest_prob=float(post.max(axis=1).max()))
    rows.append(d); print(d, flush=True)
    pd.DataFrame(rows).to_csv(os.environ["DEPTH_OUT"], index=False)
