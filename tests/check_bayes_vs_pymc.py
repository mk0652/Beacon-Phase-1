"""Not part of the normal test run: needs `pip install pymc`. Compares our sampler with PyMC
on the same data and priors.  Run:  python -m tests.check_bayes_vs_pymc"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pymc as pm

from backend.engine import bayes

if __name__ == "__main__":
    r = np.random.default_rng(3)
    n = 500
    X = r.gamma(2, 1, (n, 4)); X[:, 1] = 0.7 * X[:, 0] + 0.5 * X[:, 1]; X[:, 3] = r.standard_normal(n)
    y = X @ [0.5, 0.05, 0.3, -0.4] + 1.5 * r.standard_normal(n)
    X, y = X - X.mean(0), y - y.mean()
    pri = [dict(dist="lognormal", mean=.3, sd=.3), dict(dist="lognormal", mean=.3, sd=.6), dict(dist="lognormal", mean=.2, sd=.1), dict(dist="normal", mean=0, sd=1)]
    a = bayes.fit_pooled(X.T @ X, X.T @ y, y @ y, n, pri, draws=4000)
    with pm.Model():
        b = [pm.LogNormal(f"b{i}", *bayes.lognormal_params(p["mean"], p["sd"])) if p["dist"] == "lognormal" else pm.Normal(f"b{i}", p["mean"], p["sd"]) for i, p in enumerate(pri)]
        s = pm.HalfNormal("s", float(np.sqrt(y @ y / n)))
        pm.Normal("y", sum(b[i] * X[:, i] for i in range(4)), s, observed=y)
        t = pm.sample(2000, tune=1000, chains=4, cores=4, progressbar=False, random_seed=1)
    print("pooled: coefficient, ours mean/sd/5%/95%, PyMC mean/sd/5%/95%")
    for i in range(4):
        u, v = a["draws"][:, i], t.posterior[f"b{i}"].values.ravel()
        print(i, *[f"{f(w):.4f}" for w in (u, v) for f in (np.mean, np.std, lambda q: np.quantile(q, .05), lambda q: np.quantile(q, .95))])
    print("max rhat", max(a["rhat"]))
    # hierarchical, thin and rich segments
    g = r.choice(4, n, p=[.6, .3, .07, .03]); true = np.array([.3, .6, .4, .8])
    y = X[:, 0] * true[g] + 0.3 * X[:, 2] + r.standard_normal(n); XX = X[:, [0, 2, 3]]
    Gg = np.stack([XX[g == k].T @ XX[g == k] for k in range(4)]); cg = np.stack([XX[g == k].T @ y[g == k] for k in range(4)])
    pri = [dict(dist="lognormal", mean=.3, sd=.6)] * 2 + [dict(dist="normal", mean=0, sd=1)]
    a = bayes.fit_hier(Gg, cg, np.array([(y[g == k] ** 2).sum() for k in range(4)]), np.bincount(g).astype(float), 2, pri, draws=4000)
    with pm.Model():
        m = pm.Normal("m", *bayes.lognormal_params(.3, .6), shape=2)
        tau = pm.Weibull("tau", alpha=2, beta=.5 * np.sqrt(2), shape=2)       # Rayleigh(0.5)
        z = pm.Normal("z", shape=(4, 2)); B = pm.Deterministic("B", pm.math.exp(m + tau * z)); k = pm.Normal("k", 0, 1)
        s = pm.HalfNormal("s", float(np.sqrt(y @ y / n)))
        pm.Normal("y", (B[g] * XX[:, :2]).sum(1) + k * XX[:, 2], s, observed=y)
        t = pm.sample(2000, tune=1500, chains=4, cores=4, progressbar=False, random_seed=1, target_accept=.95)
    print("hierarchical: segment, channel, ours mean/sd, PyMC mean/sd")
    for i in range(4):
        for j in range(2):
            u, v = a["draws"][:, i, j], t.posterior["B"].values[:, :, i, j].ravel()
            print(i, j, f"{u.mean():.4f} {u.std():.4f}  {v.mean():.4f} {v.std():.4f}")
    print("max rhat", max(a["rhat"]), "divergent", a["divergences"])
