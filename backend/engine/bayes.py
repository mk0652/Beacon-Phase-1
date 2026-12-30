"""Hamiltonian Monte Carlo for Gaussian linear models with positive (LogNormal) or
Normal coefficient priors, pooled or partially pooled across segments.

The likelihood is Gaussian, so X'X, X'y and y'y hold everything the data says. The
sampler works on those, which keeps run time independent of the number of rows and
avoids a compiler toolchain on the server. tests/test_bayes_vs_pymc.py compares it
with PyMC."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _hmc(logp_grad, x0, draws, tune, chains, seed, target=0.85, progress=None, cov0=None,
         frozen=None, gibbs=None):
    """Vectorised HMC over chains with dual-averaged step size and dense mass adaptation.
    `frozen` positions are left to the `gibbs` callback, which runs once per iteration."""
    with np.errstate(all="ignore"):     # overflows on wild early steps are rejected below
        return _hmc_run(logp_grad, x0, draws, tune, chains, seed, target, progress, cov0, frozen, gibbs)


def _hmc_run(logp_grad, x0, draws, tune, chains, seed, target, progress, cov0, frozen, gibbs):
    rng = np.random.default_rng(seed)
    d = len(x0)
    cov = np.eye(d) if cov0 is None else cov0
    move = np.ones(d, bool) if frozen is None else ~frozen

    def factor(c):
        c = c[np.ix_(move, move)]
        out = np.zeros((d, d))
        out[np.ix_(move, move)] = np.linalg.cholesky(c + 1e-10 * np.eye(len(c)) * max(np.trace(c) / len(c), 1e-12))
        return out
    L = factor(cov)
    q = x0 + (rng.standard_normal((chains, d)) @ L.T) * 0.5
    lp, g = logp_grad(q)
    bad = ~np.isfinite(lp)
    if bad.any():
        q[bad] = x0
        lp, g = logp_grad(q)
    eps, mu = 0.5 / d ** 0.25, np.log(5 / d ** 0.25)
    hbar, logeps_bar, m = 0.0, 0.0, 0
    keep = np.empty((draws, chains, d))
    acc_sum, div = 0.0, 0
    buf = []
    updates = {int(tune * f) for f in (0.25, 0.45, 0.75)}
    for it in range(tune + draws):
        if gibbs is not None:
            q = gibbs(q, rng)
            lp, g = logp_grad(q)
        # positions are whitened by L, so momenta are standard normal
        p = rng.standard_normal((chains, d))
        n_leap = int(rng.integers(6, 20))
        step = eps * rng.uniform(0.85, 1.15)
        qn, gn = q.copy(), g.copy()
        pn = p + 0.5 * step * (gn @ L)
        for i in range(n_leap):
            qn = qn + step * (pn @ L.T)
            lpn, gn = logp_grad(qn)
            pn = pn + (step if i < n_leap - 1 else 0.5 * step) * (gn @ L)
        dh = (lpn - 0.5 * (pn ** 2).sum(1)) - (lp - 0.5 * (p ** 2).sum(1))
        dh = np.where(np.isfinite(dh), dh, -np.inf)
        a = np.minimum(1.0, np.exp(np.minimum(dh, 0)))
        ok = rng.uniform(size=chains) < a
        q[ok], lp[ok], g[ok] = qn[ok], lpn[ok], gn[ok]
        if it < tune:
            m += 1
            hbar += (target - a.mean() - hbar) / (m + 10)
            logeps = mu - np.sqrt(m) / 0.05 * hbar
            w = m ** -0.75
            logeps_bar = w * logeps + (1 - w) * logeps_bar
            eps = float(np.exp(logeps))
            buf.append(q.copy())
            if it in updates:
                s = np.concatenate(buf[len(buf) // 2:])
                c = np.cov(s.T).reshape(d, d)
                n = len(s)
                c = c * n / (n + 5) + np.diag(np.maximum(np.diag(c), 1e-12)) * 5 / (n + 5)
                L = factor(c)
                buf, m, hbar, logeps_bar = [], 0, 0.0, 0.0
                eps = 0.5 / d ** 0.25
                mu = np.log(5 * eps)
            if it == tune - 1:
                eps = float(np.exp(logeps_bar))
        else:
            keep[it - tune] = q
            acc_sum += a.mean()
            div += int((dh < -1000).sum())
        if progress and it % 200 == 0:
            progress(it / (tune + draws))
    return keep, acc_sum / draws, div


def rhat_ess(x: np.ndarray) -> tuple[float, float]:
    """Split R-hat and effective sample size for draws shaped (draws, chains)."""
    n = x.shape[0] // 2
    s = np.concatenate([x[:n], x[n:2 * n]], axis=1)
    m = s.shape[1]
    W = s.var(axis=0, ddof=1).mean()
    if W <= 0:
        return 1.0, float(n * m)
    B = n * s.mean(axis=0).var(ddof=1)
    var = (n - 1) / n * W + B / n
    c = s - s.mean(axis=0)
    f = np.fft.rfft(c, 2 * n, axis=0)
    ac = np.fft.irfft(f * np.conj(f), axis=0)[:n].mean(axis=1) / n
    rho = 1 - (W - ac * n / (n - 1)) / var
    tau, k = 1.0, 1
    while k + 1 < n:
        pair = rho[k] + rho[k + 1]
        if pair < 0:
            break
        tau += 2 * pair
        k += 2
    return float(np.sqrt(var / W)), float(min(n * m / tau, n * m))


def lognormal_params(mean: float, sd: float) -> tuple[float, float]:
    s2 = np.log1p((sd / mean) ** 2)
    return float(np.log(mean) - 0.5 * s2), float(np.sqrt(s2))


def fit_pooled(G, c, yy, n, priors, draws=1000, tune=700, chains=4, seed=42, progress=None):
    """priors: list of dicts {dist: 'lognormal'|'normal', mean, sd}, one per column of X.
    Returns coefficient draws (S, p) on the original scale, sigma draws and diagnostics."""
    p = len(c)
    sx = np.sqrt(np.maximum(np.diag(G) / n, 1e-300))
    sy = np.sqrt(yy / n)
    Gs, cs, yys = G / np.outer(sx, sx) / n, c / (sx * sy) / n, 1.0
    pos = np.array([q["dist"] == "lognormal" for q in priors])
    mu, sd = np.zeros(p), np.ones(p)
    for j, q in enumerate(priors):
        k = sx[j] / sy
        if pos[j]:
            m, s = lognormal_params(max(q["mean"], 1e-300), q["sd"])
            mu[j], sd[j] = m + np.log(k), s
        else:
            mu[j], sd[j] = q["mean"] * k, max(q["sd"] * k, 1e-9)

    def f(th):
        th = np.atleast_2d(th)
        b_raw, ls = th[:, :p], th[:, p]
        b = np.where(pos, np.exp(np.clip(b_raw, -60, 30)), b_raw)
        iv = np.exp(-2 * np.clip(ls, -40, 40))
        Gb = b @ Gs
        sse = n * (yys - 2 * b @ cs + (b * Gb).sum(1))
        sg = np.exp(ls)
        lp = -n * ls - 0.5 * sse * iv - 0.5 * (((b_raw - mu) / sd) ** 2).sum(1) - 0.5 * sg ** 2 + ls
        gb = n * (cs - Gb) * iv[:, None]
        gb = np.where(pos, gb * b, gb) - (b_raw - mu) / sd ** 2
        gs = -n + sse * iv - sg ** 2 + 1
        return lp, np.concatenate([gb, gs[:, None]], axis=1)

    x0 = np.append(np.where(pos, mu - 0.5 * np.minimum(sd, 2), np.clip(mu, -3, 3) * (sd < 100)), np.log(0.7))
    r = minimize(lambda v: tuple(-np.asarray(u[0], float) if i == 0 else -u[0] for i, u in enumerate(f(v))),
                 x0, jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 6000})
    x0 = r.x
    # curvature at the mode gives the first mass matrix
    H = np.empty((p + 1, p + 1))
    for j in range(p + 1):
        h = 1e-4 * max(1, abs(x0[j]))
        e = np.zeros(p + 1); e[j] = h
        H[j] = -(f(x0 + e)[1][0] - f(x0 - e)[1][0]) / (2 * h)
    w, V = np.linalg.eigh((H + H.T) / 2)
    cov0 = (V / np.maximum(w, 0.05)) @ V.T
    keep, acc, div = _hmc(f, x0, draws, tune, chains, seed, progress=progress, cov0=cov0)
    diag = [rhat_ess(keep[:, :, j]) for j in range(p + 1)]
    flat = keep.reshape(-1, p + 1)
    b = np.where(pos, np.exp(flat[:, :p]), flat[:, :p]) * sy / sx
    return {"draws": b, "sigma": np.exp(flat[:, p]) * sy, "rhat": [d[0] for d in diag], "ess": [d[1] for d in diag],
            "accept": float(acc), "divergences": int(div)}


def fit_hier(Gg, cg, yyg, ng, J, priors, pool_sd=0.5, draws=1000, tune=1200, chains=4, seed=42, progress=None):
    """Partially pooled channel effects by group. The first J columns are channels whose
    effect varies by group as exp(m_j + tau_j * z_gj); the rest are shared controls.
    tau_j has a Rayleigh(pool_sd) prior, which keeps it off exactly zero."""
    g, p = len(ng), Gg.shape[1]
    K = p - J
    n = ng.sum()
    G = Gg.sum(0)
    sx, sy = np.sqrt(np.maximum(np.diag(G) / n, 1e-300)), np.sqrt(yyg.sum() / n)
    Gs, cs, yys = Gg / np.outer(sx, sx), cg / (sx * sy), yyg.sum() / sy ** 2
    mu, sd = np.zeros(J), np.ones(J)
    for j in range(J):
        m, s = lognormal_params(max(priors[j]["mean"], 1e-300), priors[j]["sd"])
        mu[j], sd[j] = m + np.log(sx[j] / sy), s
    ksd = np.array([max(priors[J + k]["sd"] * sx[J + k] / sy, 1e-9) for k in range(K)]) if K else np.ones(0)
    d = 2 * J + g * J + K + 1

    def split(th):
        i = 0
        m = th[:, i:i + J]; i += J
        lt = th[:, i:i + J]; i += J
        z = th[:, i:i + g * J].reshape(-1, g, J); i += g * J
        return m, lt, z, th[:, i:i + K], th[:, -1]

    # Per channel: "centred" samples log-effects directly (best when each segment has plenty of
    # data), otherwise standardised deviations are sampled (best when segments are thin).
    cen = np.zeros(J, bool)

    def f(th):
        th = np.atleast_2d(th)
        m, lt, z, k, ls = split(th)
        tau = np.exp(np.clip(lt, -20, 5))
        dev = np.where(cen, (z - m[:, None]) / tau[:, None], z)
        bch = np.exp(np.clip(np.where(cen, z, m[:, None] + tau[:, None] * z), -60, 30))
        b = np.concatenate([bch, np.broadcast_to(k[:, None], (len(th), g, K))], axis=2)
        Gb = np.einsum("cgp,gpq->cgq", b, Gs)
        iv = np.exp(-2 * np.clip(ls, -40, 40))
        sse = yys - 2 * np.einsum("cgp,gp->c", b, cs) + (b * Gb).sum((1, 2))
        sg = np.exp(ls)
        lp = (-n * ls - 0.5 * sse * iv - 0.5 * (((m - mu) / sd) ** 2).sum(1) - 0.5 * (dev ** 2).sum((1, 2)) - g * (lt * cen).sum(1)
              - 0.5 * ((tau / pool_sd) ** 2).sum(1) + 2 * lt.sum(1) - 0.5 * ((k / ksd) ** 2).sum(1) - 0.5 * sg ** 2 + ls)
        r = (cs - Gb) * iv[:, None, None]
        ge = r[:, :, :J] * bch
        gm = np.where(cen, (dev / tau[:, None]).sum(1), ge.sum(1)) - (m - mu) / sd ** 2
        gt = np.where(cen, (dev ** 2).sum(1) - g, (ge * z).sum(1) * tau) - (tau / pool_sd) ** 2 + 2
        gz = np.where(cen, ge - dev / tau[:, None], ge * tau[:, None] - z)
        gk = r[:, :, J:].sum(1) - k / ksd ** 2
        gs = -n + sse * iv - sg ** 2 + 1
        return lp, np.concatenate([gm, gt, gz.reshape(len(th), -1), gk, gs[:, None]], axis=1)

    x0 = np.zeros(d)
    x0[:J], x0[J:2 * J], x0[-1] = mu - 0.5 * np.minimum(sd, 2), np.log(pool_sd * 0.6), np.log(0.7)
    free = np.ones(d, bool); free[J:2 * J] = False      # hold tau while finding a start point

    def obj(v):
        x = x0.copy(); x[free] = v
        lp, gr = f(x)
        return -float(lp[0]), -gr[0][free]
    r = minimize(obj, x0[free], jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 6000})
    x0[free] = r.x
    m, lt, z, _, ls = split(x0[None])
    u = m[0] + np.exp(lt[0]) * z[0]                     # log-effects by segment at the start point
    se = np.exp(ls[0]) / np.sqrt(np.maximum(np.einsum("gjj->gj", Gs[:, :J, :J]), 1e-300)) / np.exp(u)
    cen = np.median(se, axis=0) < 0.4 * pool_sd
    zz = np.where(cen, u, z[0])
    x0[2 * J:2 * J + g * J] = zz.ravel()
    H = np.empty((d, d))
    for j in range(d):
        e = np.zeros(d); e[j] = 1e-4 * max(1, abs(x0[j]))
        H[j] = -(f(x0 + e)[1][0] - f(x0 - e)[1][0]) / (2 * e[j])
    w, V = np.linalg.eigh((H + H.T) / 2)
    cov0 = (V / np.maximum(w, 0.3)) @ V.T
    frozen = np.zeros(d, bool)
    frozen[:J], frozen[J:2 * J] = cen, cen

    def gibbs(q, rng):
        """Exact draw of the centre and random-walk draws of the spread, for centred channels."""
        q = q.copy()
        m, lt, u, _, _ = split(q)
        C = len(q)
        prec = g * np.exp(-2 * lt) + 1 / sd ** 2
        mean = (u.sum(1) * np.exp(-2 * lt) + mu / sd ** 2) / prec
        m = np.where(cen, mean + rng.standard_normal((C, J)) / np.sqrt(prec), m)
        ss = ((u - m[:, None]) ** 2).sum(1)

        def lpt(v):
            return -g * v - 0.5 * ss * np.exp(-2 * v) - 0.5 * np.exp(2 * v) / pool_sd ** 2 + 2 * v
        for step in (1.5, 0.7, 0.3, 0.7, 1.5):
            new = lt + step * rng.standard_normal((C, J))
            ok = cen & (np.log(rng.uniform(size=(C, J))) < lpt(new) - lpt(lt))
            lt = np.where(ok, new, lt)
        q[:, :J], q[:, J:2 * J] = m, lt
        return q
    keep, acc, div = _hmc(f, x0, draws, tune, chains, seed, target=0.9, progress=progress, cov0=cov0,
                          frozen=frozen if cen.any() else None, gibbs=gibbs if cen.any() else None)
    diag = [rhat_ess(keep[:, :, j]) for j in range(d)]
    m, lt, z, k, ls = split(keep.reshape(-1, d))
    b = np.exp(np.where(cen, z, m[:, None] + np.exp(lt)[:, None] * z)) * (sy / sx[:J])
    return {"draws": b, "control_draws": k * sy / sx[J:], "tau": np.exp(lt), "sigma": np.exp(ls) * sy,
            "rhat": [x[0] for x in diag], "ess": [x[1] for x in diag], "accept": float(acc), "divergences": int(div)}
