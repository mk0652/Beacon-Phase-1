"""Model specification, estimation and diagnostics.

One route for every model family:
  1. transform channels inside each entity (transforms.py), build the design (panel.py)
  2. remove entity effects (none / random / fixed) and, if asked, period effects
  3. estimate on the training periods, score the held-out periods
  4. re-estimate on the whole window for the reported result
"""
from __future__ import annotations

import copy
import time

import numpy as np
from scipy import stats

from . import bayes, transforms as tf
from .panel import Panel, SEASON_CHOICES, TREND_CHOICES, build_design, channel_values

FAMILIES = {
    "ols": {"label": "OLS", "what": "Ordinary least squares with intervals clustered by entity. The plain benchmark: unbiased, but unstable when channels move together, and it can give negative effects."},
    "nnls": {"label": "Positive OLS", "what": "Least squares with channel effects held at zero or above. Use when a channel cannot plausibly reduce sales but plain OLS says so."},
    "ridge": {"label": "Ridge", "what": "Shrinks channel effects towards zero to steady them when channels are correlated. Effects are biased low when the penalty is large."},
    "enet": {"label": "Elastic net", "what": "Like ridge, but can drop weak channels entirely. Use to screen a long channel list."},
    "bayes": {"label": "Bayesian", "what": "Combines the data with a stated prior for each channel (positive LogNormal by default) and reports a full range of plausible effects."},
    "bayes_hier": {"label": "Bayesian hierarchical", "what": "Lets each segment have its own channel effects while sharing strength between segments. Use when response differs by segment or data is thin in some."},
}
ENTITY_EFFECTS = {"fixed": "Fixed: compare each entity only with itself over time",
                  "random": "Random: mix of within and between comparison",
                  "none": "None: pool all entities together"}

DEFAULT_CONTROLS = {"carryover": False, "trend": "linear", "seasonality": "annual", "events": []}


def default_spec(level, target, channels, **kw) -> dict:
    return {"level": level, "target": target, "channels": channels, "window": {"start": None, "end": None},
            "holdout": 3, "size": None, "weighted": True, "interactions": [], "controls": dict(DEFAULT_CONTROLS), "entity_effect": "fixed",
            "family": "ols", "params": {}, "priors": {}, "group_by": None, "residual_of": None, **kw}


def clean_spec(spec: dict) -> dict:
    s = copy.deepcopy({**default_spec("dma", "", []), **spec})
    if s["family"] not in FAMILIES:
        raise ValueError(f"Unknown model type '{s['family']}'.")
    if s["entity_effect"] not in ENTITY_EFFECTS:
        raise ValueError(f"Unknown entity effect '{s['entity_effect']}'.")
    c = s["controls"] = {**DEFAULT_CONTROLS, **(s["controls"] or {})}
    if c["trend"] not in TREND_CHOICES or c["seasonality"] not in SEASON_CHOICES:
        raise ValueError("Unknown trend or seasonality option.")
    names = [ch["name"] for ch in s["channels"]]
    if len(set(names)) != len(names):
        raise ValueError("A channel appears twice in the model.")
    for ch in s["channels"]:
        ch["transform"] = tf.clean_transform(ch.get("transform"))
        ch["per"] = ch.get("per") or None
    s["holdout"] = int(s["holdout"] or 0)
    if s["family"] == "bayes_hier" and not s.get("group_by"):
        raise ValueError("A hierarchical model needs a segment to vary by.")
    return s


# ------------------------------------------------------------------ linear algebra
def _solve(G, c, J, lam=0.0, l1=0.0, positive=False):
    """Batched solve of min 1/2 b'Gb - c'b + lam*((1-l1)/2 |a|^2 + l1 |a|_1) where a = first J
    coefficients (channels). Controls are unpenalised. G: (B,p,p), c: (B,p)."""
    B, p = c.shape
    K = p - J
    if K:
        Gcc = G[:, J:, J:]
        d = np.einsum("bii->bi", Gcc)
        Gcc = Gcc + np.eye(K) * (d.max(1)[:, None, None] * 1e-11)
        sol = np.linalg.solve(Gcc, np.concatenate([G[:, J:, :J], c[:, J:, None]], axis=2))
        P, q = sol[:, :, :J], sol[:, :, J]
        S = G[:, :J, :J] - G[:, :J, J:] @ P
        s = c[:, :J] - np.einsum("bjk,bk->bj", G[:, :J, J:], q)
    else:
        S, s = G, c
    if not positive and l1 == 0:
        d = np.einsum("bii->bi", S)
        A = S + np.eye(J) * (lam + np.maximum(d.max(1), 1e-300)[:, None, None] * 1e-11)
        a = np.linalg.solve(A, s[:, :, None])[:, :, 0]
    else:
        a = np.zeros((B, J))
        diag = np.einsum("bii->bi", S) + lam * (1 - l1) + 1e-300
        r = s.copy()                                   # s - S a
        for _ in range(2000):
            biggest = 0.0
            for j in range(J):
                rho = r[:, j] + S[:, j, j] * a[:, j]
                new = np.sign(rho) * np.maximum(np.abs(rho) - lam * l1, 0) / diag[:, j]
                if positive:
                    new = np.maximum(new, 0)
                step = new - a[:, j]
                r -= S[:, :, j] * step[:, None]
                a[:, j] = new
                biggest = max(biggest, float(np.max(np.abs(step) * np.sqrt(diag[:, j]))))
            if biggest < 1e-9 * float(np.sqrt(np.abs(c).max() + 1e-300)):
                break
    b = np.concatenate([a, q - np.einsum("bkj,bj->bk", P, a)], axis=1) if K else a
    return b


class _Prepared:
    """Data with entity / period effects removed, plus what is needed to add them back."""

    def __init__(self, X, y, effect, period, weight=None):
        E, T, p = X.shape
        w = np.ones(E) if weight is None else weight / weight.mean()
        self.w = w
        self.period = period
        if effect == "none":
            theta = 0.0
        elif effect == "fixed":
            theta = 1.0
        else:
            theta = _random_theta(X, y, period)
        self.theta = theta
        self.xm, self.ym = X.mean(1), y.mean(1)
        Xd = X - theta * self.xm[:, None]
        yd = y - theta * self.ym[:, None]
        xt, yt = np.tensordot(w, Xd, 1) / E, w @ yd / E          # weighted mean per period
        if period:
            Xd, yd = Xd - xt, yd - yt
        elif theta < 1:                                 # intercept, removed by centring
            Xd, yd = Xd - xt.mean(0), yd - yt.mean()
        rw = np.sqrt(w)[:, None]
        self.X, self.y = Xd * rw[:, :, None], yd * rw

    def effects(self, X, y, b):
        """(entity effect incl. intercept, period effect) for coefficients b (p,) or (E,p)."""
        r = y - (np.einsum("etp,ep->et", X, b) if b.ndim == 2 else X @ b)
        T = r.shape[1]
        mu = (self.w @ r).mean() / len(r)
        shrink = 1 - (1 - self.theta) ** 2 if self.theta < 1 else 1.0
        ent = mu + shrink * (r.mean(1) - mu)
        per = self.w @ (r - ent[:, None]) / len(r) if self.period else np.zeros(T)
        return ent, per


def _random_theta(X, y, period):
    E, T, p = X.shape
    if E < 8:
        return 0.0
    Xw, yw = X - X.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    if period:
        Xw, yw = Xw - Xw.mean(0), yw - yw.mean(0)
    A = Xw.reshape(-1, p)
    b = np.linalg.lstsq(A.T @ A, A.T @ yw.ravel(), rcond=1e-10)[0]
    s2e = ((yw - Xw @ b) ** 2).sum() / max(E * (T - 1) - p, 1)
    ub = (y - X @ b).mean(1)
    s2u = max(ub.var(ddof=1) - s2e / T, 0.0)
    return float(1 - np.sqrt(s2e / (T * s2u + s2e))) if s2e > 0 else 0.0


def _cluster_grams(X, y, by_period_blocks=False):
    if by_period_blocks:            # too few entities to resample: use 3-period blocks
        T = X.shape[1]
        k = np.arange(T) // 3
        G = np.stack([np.einsum("etp,etq->pq", X[:, k == i], X[:, k == i]) for i in range(k.max() + 1)])
        c = np.stack([np.einsum("etp,et->p", X[:, k == i], y[:, k == i]) for i in range(k.max() + 1)])
        return G, c
    return np.einsum("etp,etq->epq", X, X, optimize=True), np.einsum("etp,et->ep", X, y)


def _choose_lambda(prep, J, l1, positive, scale):
    """Rolling-origin choice of penalty: fit on early periods, score the next block."""
    X, y = prep.X / scale, prep.y
    T = X.shape[1]
    Gt = np.einsum("etp,etq->tpq", X, X, optimize=True)
    ct, yt = np.einsum("etp,et->tp", X, y), (y ** 2).sum(0)
    N = X.shape[0]
    lams = np.concatenate([[0], np.logspace(-5, 1, 19)])
    err = np.zeros(len(lams))
    folds = [(T - 3 * k, T - 3 * (k - 1)) for k in (3, 2, 1) if T - 3 * k >= 9] or [(int(T * 0.75), T)]
    for a, z in folds:
        G, c = Gt[:a].sum(0) / (a * N), ct[:a].sum(0) / (a * N)
        for i, lam in enumerate(lams):
            b = _solve(G[None], c[None], J, lam, l1, positive)[0]
            err[i] += yt[a:z].sum() - 2 * b @ ct[a:z].sum(0) + b @ Gt[a:z].sum(0) @ b
    i = int(np.argmin(err))
    return float(lams[i]), [{"lambda": float(l), "error": float(e / err.min())} for l, e in zip(lams, err)]


def _estimate(prep, d, spec, refs, boot=200, seed=7, quick=False, progress=None, groups=None, prior_info=None):
    """Return point estimate (p,), draws (S,p) or grouped equivalents and family extras."""
    X, y = prep.X, prep.y
    E, T, p = X.shape
    J = len([k for k in d.kinds if k in ("channel", "interaction")])
    fam, prm = spec["family"], spec.get("params") or {}
    n = E * T
    extra: dict = {}
    if fam in ("bayes", "bayes_hier"):
        draws, tune = int(prm.get("draws", 1000)), int(prm.get("tune", 800))
        if quick:
            draws, tune = min(draws, 300), min(tune, 400)
        ch, seed = int(prm.get("chains", 4)), int(prm.get("seed", 42))
        if fam == "bayes":
            Xf = X.reshape(-1, p)
            r = bayes.fit_pooled(Xf.T @ Xf, Xf.T @ y.ravel(), float((y ** 2).sum()), n, prior_info, draws, tune, ch, seed, progress)
            extra = {k: r[k] for k in ("rhat", "ess", "accept", "divergences")}
            return r["draws"].mean(0), r["draws"], extra
        g, labels = groups
        Gg = np.stack([np.einsum("etp,etq->pq", X[g == k], X[g == k], optimize=True) for k in range(len(labels))])
        cg = np.stack([np.einsum("etp,et->p", X[g == k], y[g == k]) for k in range(len(labels))])
        yy = np.array([(y[g == k] ** 2).sum() for k in range(len(labels))])
        ng = np.array([(g == k).sum() * T for k in range(len(labels))], float)
        r = bayes.fit_hier(Gg, cg, yy, ng, J, prior_info, float(prm.get("pool_sd", 0.5)), draws, max(tune, 600 if quick else 1000), ch, seed, progress)
        extra = {k: r[k] for k in ("rhat", "ess", "accept", "divergences")}
        full = np.concatenate([r["draws"], np.broadcast_to(r["control_draws"][:, None], (len(r["draws"]), len(labels), p - J))], axis=2)
        return full.mean(0), full, extra

    positive = fam == "nnls" or bool(prm.get("positive", fam in ("ridge", "enet")))
    if fam == "ols":
        positive = False
    scale = np.sqrt((X ** 2).mean((0, 1)))
    scale[scale == 0] = 1.0
    lam, l1 = 0.0, 0.0
    if fam in ("ridge", "enet"):
        l1 = float(prm.get("l1_ratio", 0.5)) if fam == "enet" else 0.0
        if prm.get("lambda") in (None, "", "auto"):
            lam, extra["lambda_path"] = _choose_lambda(prep, J, l1, positive, scale)
        else:
            lam = float(prm["lambda"])
        extra["lambda"] = lam
        extra["l1_ratio"] = l1
    few = E < 8
    Ge, ce = _cluster_grams(X / scale, y, few)
    b = _solve(Ge.sum(0)[None] / n, ce.sum(0)[None] / n, J, lam, l1, positive)[0]
    C = len(Ge)
    if fam == "ols":
        bread = np.linalg.pinv(Ge.sum(0), rcond=1e-11, hermitian=True)
        sc = ce - np.einsum("epq,q->ep", Ge, b)
        V = bread @ (sc.T @ sc) @ bread * (C / max(C - 1, 1))
        rng = np.random.default_rng(seed)
        w, U = np.linalg.eigh((V + V.T) / 2)
        z = rng.standard_normal((2000, p)) * np.sqrt(np.maximum(w, 0))
        draws = b + z @ U.T
        se = np.sqrt(np.maximum(np.diag(V), 1e-300))
        extra["se"] = list(se / scale)
        extra["p_value"] = list(2 * stats.t.sf(np.abs(b / se), max(C - 1, 1)))
    else:
        rng = np.random.default_rng(seed)
        W = rng.multinomial(C, np.full(C, 1 / C), size=40 if quick else boot).astype(float)
        GB = (W @ Ge.reshape(C, -1)).reshape(-1, p, p) / n
        draws = _solve(GB, W @ ce / n, J, lam, l1, positive)
    return b / scale, draws / scale, extra


# ------------------------------------------------------------------ diagnostics
def _r2(y, f):
    s = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - f) ** 2).sum() / s) if s > 0 else None


def _wape(y, f):
    return float(np.abs(y - f).sum() / np.abs(y).sum() * 100) if np.abs(y).sum() > 0 else None


def vif(X, idx):
    """Variance inflation of each channel given every other column, after effects are removed."""
    A = X.reshape(-1, X.shape[2])
    s = np.sqrt((A ** 2).mean(0)); s[s == 0] = 1
    R = (A / s).T @ (A / s) / len(A)
    inv = np.linalg.pinv(R, rcond=1e-10, hermitian=True)
    return {i: float(max(inv[i, i], 1.0)) for i in idx}


def build_priors(spec, d, prep, total_sales, zsum):
    """Priors on the coefficient scale from stated impact shares. Everything is returned for display."""
    info, table = [], []
    p_cfg = spec.get("priors") or {}
    sdy = float(prep.y.std()) or 1.0
    for i, (n, k) in enumerate(zip(d.names, d.kinds)):
        if k in ("channel", "interaction"):
            q = p_cfg.get(n) or {}
            kind = q.get("dist", "lognormal")
            if q.get("impact_pct") not in (None, ""):
                pct, rel, src = float(q["impact_pct"]), float(q.get("rel_sd", 1.0)), q.get("source") or "set by user"
            else:
                pct, rel, src = 2.0, float(q.get("rel_sd", 3.0)), "weak default"
            if pct <= 0 or rel <= 0:
                raise ValueError(f"The prior for {n} needs an expected impact and a width above 0.")
            unit = zsum[i] / total_sales * 100      # impact % per unit of coefficient
            if unit <= 0:
                raise ValueError(f"{n} has no activity in the modelling window, so it cannot be estimated. Remove it or widen the window.")
            mean = pct / unit
            if kind == "normal":
                info.append({"dist": "normal", "mean": mean if src != "weak default" else 0.0, "sd": rel * mean})
            else:
                info.append({"dist": "lognormal", "mean": mean, "sd": rel * mean})
            table.append({"name": n, "dist": kind, "impact_pct": pct, "rel_sd": rel, "source": src})
        else:
            sx = float(prep.X[:, :, i].std()) or 1.0
            info.append({"dist": "normal", "mean": 0.0, "sd": 10 * sdy / sx})
    return info, table


# ------------------------------------------------------------------ main entry points
def fit(panel: Panel, spec: dict, outcome: np.ndarray | None = None, progress=None) -> dict:
    t0 = time.time()
    spec = clean_spec(spec)
    d = build_design(panel, spec, outcome)
    E, T, p = d.X.shape
    J = len(d.channel_idx)
    dead = [d.names[i] for i in d.channel_idx if np.ptp(d.X[:, :, i]) == 0]
    if dead:
        raise ValueError(f"No variation in the modelling window for: {', '.join(dead)}. Remove them or widen the window.")
    period = spec["controls"]["seasonality"] == "period"
    keep = [i for i, n in enumerate(d.names) if not (period and d.kinds[i] == "control")]
    X, names, kinds = d.X[:, :, keep], [d.names[i] for i in keep], [d.kinds[i] for i in keep]
    d.names, d.kinds, d.X = names, kinds, X
    if E * T <= p + 5:
        raise ValueError(f"Too few rows ({E * T}) for {p} terms.")
    groups = None
    if spec["family"] == "bayes_hier":
        gcol = spec["group_by"]
        if gcol not in panel.attrs:
            raise ValueError(f"Segment '{gcol}' is not in the dataset.")
        lab = panel.attrs[gcol].astype(str).to_numpy()
        labels, g = np.unique(lab, return_inverse=True)
        if not 2 <= len(labels) <= 25:
            raise ValueError(f"'{gcol}' has {len(labels)} values. A hierarchical model needs 2 to 25.")
        groups = (g, list(labels))
    H = spec["holdout"]
    if H and T - H < 10:
        raise ValueError(f"Holding out {H} of {T} periods leaves too few to fit. Hold out fewer.")
    say = progress or (lambda *_: None)

    def run(tr, quick, prog=None):
        prep = _Prepared(X[:, tr], d.y[:, tr], spec["entity_effect"], period, d.size if spec.get("weighted") and spec.get("size") else None)
        zs = (X[:, tr] * d.size[:, None, None]).sum((0, 1))
        pinfo, ptable = (None, None)
        if spec["family"].startswith("bayes"):
            pinfo, ptable = build_priors(spec, d, prep, float(d.total[:, tr].sum()), zs)
        b, draws, extra = _estimate(prep, d, spec, None, quick=quick, progress=prog, groups=groups, prior_info=pinfo)
        be = b[groups[0]] if groups else b
        ent, per = prep.effects(X[:, tr], d.y[:, tr], be)
        return prep, b, be, draws, extra, ent, per, ptable, pinfo

    def predict(be, ent, per, sel):
        Xb = np.einsum("etp,ep->et", X[:, sel], be) if be.ndim == 2 else X[:, sel] @ be
        return Xb + ent[:, None] + per

    metrics: dict = {"entities": E, "periods": T, "rows": E * T, "terms": p}
    sz = d.size[:, None]
    hold_nat = None
    if H:
        say(0.05, "Fitting on training periods")
        _, _, be, _, _, ent, per, _, _ = run(slice(0, T - H), True)
        fo = predict(be, ent, 0.0, slice(T - H, T))
        yo = d.y[:, T - H:]
        if period:      # future period effects are unknown: score differences between entities only
            fo = fo - fo.mean(0) + yo.mean(0)
            metrics["holdout_note"] = "Period effects cannot be forecast, so the holdout is scored on differences between entities within each period."
        metrics["holdout_r2"] = _r2(yo * sz, fo * sz)
        hold_nat = (fo * sz).sum(0)
        if not period:
            offset = (d.total[:, T - H:] - yo * sz).sum(0)
            metrics["holdout_mape_total"] = float(np.mean(np.abs(hold_nat - (yo * sz).sum(0)) / np.abs((yo * sz).sum(0) + offset)) * 100)
        # naive benchmark: each entity's training mean
        nb = np.broadcast_to(d.y[:, :T - H].mean(1, keepdims=True), yo.shape)
        metrics["holdout_r2_naive"] = _r2(yo * sz, nb * sz)
        # share of within-entity movement explained in the holdout
        dev = yo - nb
        metrics["holdout_r2_within"] = float(1 - (((yo - fo) * sz) ** 2).sum() / ((dev * sz) ** 2).sum()) if (dev ** 2).sum() > 0 else None

    say(0.35, "Fitting on the full window")
    prep, b, be, draws, extra, ent, per, ptable, pinfo = run(slice(0, T), False, lambda f: say(0.35 + 0.5 * f, "Sampling"))
    fitted = predict(be, ent, per, slice(0, T))
    res = (d.y - fitted)
    metrics["r2"] = _r2(d.y * sz, fitted * sz)
    metrics["adj_r2"] = float(1 - (1 - metrics["r2"]) * (E * T - 1) / max(E * T - p - 1, 1)) if metrics["r2"] is not None else None
    within = d.y - d.y.mean(1, keepdims=True)
    fw = fitted - fitted.mean(1, keepdims=True)
    metrics["r2_within"] = _r2(within, fw)
    ny, nf = (d.y * sz).sum(0), (fitted * sz).sum(0)
    offs = (d.total - d.y * sz).sum(0)
    metrics["r2_total"] = _r2(ny, nf)
    metrics["mape_total"] = float(np.mean(np.abs(ny - nf) / np.abs(ny + offs)) * 100)
    metrics["wape"] = _wape(d.y * sz, fitted * sz)
    r = res - res.mean(1, keepdims=True)
    den = (r ** 2).sum()
    metrics["resid_autocorr"] = float((r[:, 1:] * r[:, :-1]).sum() / den) if den > 0 else 0.0
    v = vif(prep.X, range(J))
    metrics["max_vif"] = max(v.values())
    metrics["entity_theta"] = prep.theta
    for k in ("accept", "divergences", "lambda", "l1_ratio"):
        if k in extra:
            metrics[k] = extra[k]
    if "rhat" in extra:
        metrics["max_rhat"], metrics["min_ess"] = float(np.max(extra["rhat"])), float(np.min(extra["ess"]))

    # coefficients
    g_draws = draws if groups else draws[:, None, :]              # (S, G, p)
    g_b = b if groups else b[None]
    glab = groups[1] if groups else ["All"]
    coefs = []
    for i, (n, k) in enumerate(zip(names, kinds)):
        for gi, gl in enumerate(glab if k in ("channel", "interaction") else glab[:1]):
            q = g_draws[:, gi, i]
            lo, hi = np.quantile(q, [0.05, 0.95])
            est = float(g_b[gi, i])
            coefs.append({"name": n, "kind": k, "group": gl if groups and k in ("channel", "interaction") else None, "estimate": est, "sd": float(q.std()),
                          "low": float(lo), "high": float(hi), "p_value": float(extra["p_value"][i]) if "p_value" in extra else None,
                          "vif": v.get(i)})
    rho = float(g_b[0, names.index("carryover")]) if "carryover" in names else 0.0
    say(0.9, "Working out contributions")
    result = {"spec": spec, "metrics": metrics, "coefs": coefs, "priors": ptable, "refs": d.refs, "carryover": rho,
              "lambda_path": extra.get("lambda_path"),
              "channels": names[:J], "channel_kinds": kinds[:J], "groups": glab if groups else None,
              "beta": g_b[:, :J].tolist(), "beta_draws_q": None,
              "window": [str(panel.periods[d.sl][0].date()), str(panel.periods[d.sl][-1].date())],
              "seconds": None}
    # thinned draws, kept so that intervals can be recomputed for any reporting period
    S = g_draws.shape[0]
    pick = np.linspace(0, S - 1, min(200, S)).astype(int)
    result["beta_draws"] = np.round(g_draws[pick][:, :, :J], 12).tolist()
    # national components by period
    Z = X[:, :, :J] * sz[:, :, None]
    ch_t = np.stack([np.einsum("etj,ej->tj", Z, g_b[groups[0]][:, :J]) if groups else (Z.sum(0) * g_b[0, :J])])[0]
    comp = {n: ch_t[:, i] for i, n in enumerate(names[:J])}
    if "carryover" in names:
        comp["carryover"] = (X[:, :, names.index("carryover")] * sz).sum(0) * rho
    ev = [i for i, n in enumerate(names) if n.startswith("event_")]
    for i in ev:
        comp[names[i]] = (X[:, :, i] * sz).sum(0) * (g_b[0, i])
    offset = d.total.sum(0) - ny                                     # explained by the first-stage model
    base = nf - sum(comp.values())
    result["series"] = {"period": [str(x.date()) for x in panel.periods[d.sl]], "actual": d.total.sum(0).tolist(),
                        "fitted": (nf + offset).tolist(), "first_stage": offset.tolist(),
                        "holdout": (hold_nat + offset[T - H:]).tolist() if hold_nat is not None else None,
                        "base": base.tolist(), "components": {k: np.asarray(x).tolist() for k, x in comp.items()}}
    seg_res = res * sz
    result["residuals"] = _residual_summary(seg_res, fitted * sz)
    result["seconds"] = round(time.time() - t0, 1)
    return result


def _residual_summary(res, fit):
    f, r = fit.ravel(), res.ravel()
    q = np.quantile(f, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(q, f, side="right") - 1, 0, 9)
    return [{"bin": i + 1, "fitted": float(f[idx == i].mean()), "mean_residual": float(r[idx == i].mean())} for i in range(10) if (idx == i).any()]


def channel_contribution(panel: Panel, result: dict, factor: dict | None = None) -> np.ndarray:
    """Contribution of every channel for every entity and period: (E, T, J), in outcome units.
    `factor` scales raw activity, e.g. {'calls': 1.2}."""
    spec = result["spec"]
    size = panel.size(spec.get("size"))
    z = {}
    for ch in spec["channels"]:
        f = (factor or {}).get(ch["name"], 1.0)
        z[ch["name"]], _ = tf.apply(channel_values(panel, ch, f), ch["transform"], result["refs"][ch["name"]])
    B = group_beta(panel, result)
    out = np.empty((*panel.shape, len(result["channels"])))
    for j, n in enumerate(result["channels"]):
        if result["channel_kinds"][j] == "interaction":
            a, b = n.split(" x ")
            v = z[a] * z[b]
        else:
            v = z[n]
        out[:, :, j] = v * B[:, j][:, None] * size[:, None]
    return out

def group_index(panel, result):
    if not result.get("groups"):
        return np.zeros(len(panel.entities), int)
    lab = panel.attrs[result["spec"]["group_by"]].astype(str).to_numpy()
    look = {g: i for i, g in enumerate(result["groups"])}
    return np.array([look[x] for x in lab])


def group_beta(panel, result):
    return np.asarray(result["beta"])[group_index(panel, result)]
