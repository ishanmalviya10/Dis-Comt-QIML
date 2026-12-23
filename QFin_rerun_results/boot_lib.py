import numpy as np
def orig_pvalue(a, b, B=1000, L=21, seed=20260728):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = min(len(a), len(b)); d = a[:n]-b[:n]; obs = d.mean()
    nb = int(np.ceil(n/L)); cnt = 0
    for _ in range(B):
        st = rng.integers(0, max(n-L, 1), nb)
        samp = np.concatenate([d[s:s+L] for s in st])[:n]
        if (samp-obs).mean() >= obs: cnt += 1
    return cnt/B, obs

def cbb_indices(n, L, rng):
    """circular block bootstrap indices"""
    nb = int(np.ceil(n/L)); st = rng.integers(0, n, nb)
    return (st[:, None] + np.arange(L)[None, :]).ravel()[:n] % n

def mean_diff_test(d, L, B=10000, seed=20260728):
    """two-sided p and 95% percentile CI for mean(d), circular block bootstrap."""
    rng = np.random.default_rng(seed); d = np.asarray(d, float); n = len(d); obs = d.mean()
    bs = np.array([d[cbb_indices(n, L, rng)].mean() for _ in range(B)])
    p = 2*min(np.mean(bs-obs >= abs(obs)) , 1) if False else np.mean(np.abs(bs-obs) >= abs(obs))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return obs, p, lo, hi

def sharpe(x, rf=0.03, td=252):
    return (x.mean()*td - rf)/(x.std(ddof=1)*np.sqrt(td))

def sharpe_diff_test(ra, rb, L=21, B=10000, seed=20260728):
    """paired circular block bootstrap of the full-period annualised Sharpe difference (daily returns)."""
    rng = np.random.default_rng(seed); ra, rb = np.asarray(ra), np.asarray(rb); n = len(ra)
    obs = sharpe(ra)-sharpe(rb); bs = np.empty(B)
    for k in range(B):
        i = cbb_indices(n, L, rng); bs[k] = sharpe(ra[i])-sharpe(rb[i])
    p = np.mean(np.abs(bs-obs) >= abs(obs))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return obs, p, lo, hi

def lw_sharpe_test(ra, rb, td=252):
    """Ledoit-Wolf (2008) HAC test of equal Sharpe ratios (Parzen kernel, Andrews-type bandwidth). two-sided p."""
    from scipy import stats
    ra, rb = np.asarray(ra, float), np.asarray(rb, float); T = len(ra)
    m1, m2 = ra.mean(), rb.mean(); g1, g2 = (ra**2).mean(), (rb**2).mean()
    s1, s2 = np.sqrt(g1-m1**2), np.sqrt(g2-m2**2)
    delta = m1/s1 - m2/s2
    y = np.column_stack([ra-m1, rb-m2, ra**2-g1, rb**2-g2])
    # Parzen kernel, bandwidth ~ T^(1/5)*? simple rule
    bw = int(np.floor(4*(T/100)**(2/9))) + 1
    Psi = y.T@y/T
    for j in range(1, bw+1):
        x = j/(bw+1)
        w = 1-6*x**2+6*x**3 if x <= .5 else 2*(1-x)**3
        G = y[j:].T@y[:-j]/T; Psi += w*(G+G.T)
    Psi *= T/(T-4)
    grad = np.array([g1/(g1-m1**2)**1.5, -g2/(g2-m2**2)**1.5, -0.5*m1/(g1-m1**2)**1.5, 0.5*m2/(g2-m2**2)**1.5])
    se = np.sqrt(grad@Psi@grad/T)
    z = delta/se
    return delta*np.sqrt(td), 2*(1-stats.norm.cdf(abs(z)))
