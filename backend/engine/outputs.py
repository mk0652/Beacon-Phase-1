"""Impact, ROI, response curves, scenarios and deep-dives from a fitted model.

All numbers come from the stored coefficients and saturation references. Manual curve
adjustments change projections only, never coefficients or past contributions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import transforms as tf
from .model import group_index
from .panel import Panel, channel_values

FACTORS = np.round(np.linspace(0, 2, 21), 2)


class Attribution:
    """Sums of transformed activity by response group and period, for any activity multiplier."""

    def __init__(self, panel: Panel, result: dict, start=None, end=None):
        self.p, self.r, self.spec = panel, result, result["spec"]
        w = panel.window(start or result["window"][0], end or result["window"][1])
        lo = panel.window(result["window"][0], result["window"][1])
        self.sl = slice(max(w.start, lo.start), min(w.stop, lo.stop))
        if self.sl.stop <= self.sl.start:
            raise ValueError("The reporting period does not overlap the modelling window.")
        self.g = group_index(panel, result)
        self.G = len(result.get("groups") or ["All"])
        self.size = panel.size(self.spec.get("size"))
        self.names, self.kinds = result["channels"], result["channel_kinds"]
        self.ch = {c["name"]: c for c in self.spec["channels"]}
        self.beta = np.asarray(result["beta"])                      # (G, J)
        self.draws = np.asarray(result["beta_draws"])               # (S, G, J)
        self.z = {n: self.trans(n, 1.0) for n in self.ch}
        self.spend_t = {n: panel.spend[n][self.sl] for n in self.ch if n in panel.spend}

    def trans(self, n, f):
        c = self.ch[n]
        return tf.apply(channel_values(self.p, c, f), c["transform"], self.r["refs"][n])[0]

    def term(self, j, z):
        n = self.names[j]
        if self.kinds[j] == "interaction":
            a, b = n.split(" x ")
            return z[a] * z[b]
        return z[n]

    def by_entity(self, j, z=None):
        """(E, T_report) contribution of term j."""
        return self.term(j, z or self.z)[:, self.sl] * (self.size * self.beta[self.g, j])[:, None]

    def sums(self, j, z=None):
        """Transformed activity x size summed by response group: contribution = sums . beta."""
        v = self.term(j, z or self.z)[:, self.sl].sum(1) * self.size
        return np.bincount(self.g, v, self.G)

    def point_draws(self, s, j):
        return float(s @ self.beta[:, j]), self.draws[:, :, j] @ s

    def total_with(self, n, f):
        """Total contribution of every term that involves channel n when its activity is scaled by f."""
        z = dict(self.z); z[n] = self.trans(n, f)
        est, dr = 0.0, 0.0
        for j, m in enumerate(self.names):
            if m == n or (self.kinds[j] == "interaction" and n in m.split(" x ")):
                e, d = self.point_draws(self.sums(j, z), j)
                est += e; dr = dr + d
        return est, dr


def _ci(d, lo=5, hi=95):
    return [float(x) for x in np.percentile(d, [lo, hi])]


def evidence(est, low, high):
    if est <= 0 or low <= 0 and high <= 0:
        return "weak"
    hw = (high - low) / 2 / abs(est) if est else np.inf
    return "strong" if hw < 0.5 else "moderate" if hw < 1.0 else "weak"


def summary(stages: list[tuple[Panel, dict]], econ: dict, start=None, end=None) -> dict:
    """Combined impact table for one or two stages (HCP, then market on the residual).
    econ: {value_per_unit, long_term_factor, spend: {channel: amount}}"""
    price = float(econ.get("value_per_unit") or 0) or None
    lt_user = float(econ.get("long_term_factor") or 0) or None
    override = econ.get("spend") or {}
    rows, months, notes = [], {}, []
    total = None
    for p, r in stages:
        a = Attribution(p, r, start, end)
        sales_t = p.values[r["spec"]["target"]][:, a.sl].sum(0)
        if total is None:
            total = float(sales_t.sum()); per = [str(x.date()) for x in p.periods[a.sl]]; base_sales = sales_t
        elif abs(float(sales_t.sum()) / total - 1) > 0.001:
            notes.append(f"The two datasets hold different sales totals ({total:,.0f} and {sales_t.sum():,.0f}). Shares use the first.")
        rho = r.get("carryover") or 0.0
        lt = 1 / (1 - rho) if 0 < rho < 0.98 else lt_user
        for j, n in enumerate(a.names):
            e, d = a.point_draws(a.sums(j), j)
            lo, hi = _ci(d)
            sp = float(override[n]) if override.get(n) not in (None, "") else float(a.spend_t[n].sum()) if n in a.spend_t else None
            row = {"channel": n, "kind": a.kinds[j], "level": p.level, "contribution": e, "low": lo, "high": hi, "impact_pct": e / total * 100,
                   "impact_low": lo / total * 100, "impact_high": hi / total * 100, "spend": sp, "spend_source": "set by user" if override.get(n) not in (None, "") else "data" if sp is not None else None,
                   "evidence": evidence(e, lo, hi), "roi": None, "roi_low": None, "roi_high": None, "mroi": None, "lt_roi": None}
            if n in a.ch:
                act = p.values[n][:, a.sl]
                row["activity"] = float(act.sum()) if n not in ("",) else None
                row["reach"] = float((act.sum(1) > 0).mean())
                if price and sp:
                    row.update(roi=e * price / sp, roi_low=lo * price / sp, roi_high=hi * price / sp)
                    up, _ = a.total_with(n, 1.05); dn, _ = a.total_with(n, 0.95)
                    row["mroi"] = (up - dn) * price / (0.10 * sp)
                    if lt:
                        row["lt_roi"] = row["roi"] * lt
                        row["lt_factor"] = lt
            rows.append(row)
            months[n] = a.by_entity(j).sum(0).tolist()
    promo = sum(r["impact_pct"] for r in rows)
    base_t = (base_sales - np.sum([months[n] for n in months], axis=0)).tolist()
    if not price:
        notes.append("Set the value of one unit of the outcome to see ROI.")
    for r in rows:
        if r["kind"] == "channel" and r["spend"] is None:
            notes.append(f"No spend for {r['channel']}, so it has no ROI.")
    return {"total_sales": total, "promotion_pct": promo, "baseline_pct": 100 - promo, "rows": rows, "notes": notes,
            "period": [per[0], per[-1]], "series": {"period": per, "actual": base_sales.tolist(), "baseline": base_t, "components": months},
            "value_per_unit": price}


def compare_periods(stages, econ, windows: list[dict]) -> list[dict]:
    """Contribution change between reporting periods, e.g. year on year."""
    return [{"label": w["label"], **{k: v for k, v in summary(stages, econ, w["start"], w["end"]).items() if k in ("total_sales", "promotion_pct", "baseline_pct", "rows", "period")}} for w in windows]


def curves(stages, econ, adjustments: dict | None = None, start=None, end=None, factors=FACTORS) -> list[dict]:
    """Response to scaling each channel's activity from 0 to 2 times its actual pattern."""
    price = float(econ.get("value_per_unit") or 0) or None
    override = econ.get("spend") or {}
    out = []
    for p, r in stages:
        a = Attribution(p, r, start, end)
        for n in a.ch:
            zero, dz = a.total_with(n, 0.0)
            pts = [(a.total_with(n, f)) for f in factors]
            y = np.array([e - zero for e, _ in pts]); D = np.array([d - dz for _, d in pts])
            sp = float(override[n]) if override.get(n) not in (None, "") else float(a.spend_t[n].sum()) if n in a.spend_t else None
            adj = (adjustments or {}).get(n) or {}
            h, k = float(adj.get("height", 1.0)), float(adj.get("curvature", 1.0))
            i1 = int(np.argmin(np.abs(np.asarray(factors) - 1)))
            def shape(v):
                b = v[i1]
                if b <= 0:
                    return v * h
                return h * b * np.power(np.maximum(v, 0) / b, k)
            y2 = shape(y) if (h, k) != (1.0, 1.0) else None
            lo, hi = np.percentile(D, [5, 95], axis=1)
            out.append({"channel": n, "level": p.level, "spend": sp, "adjusted": y2 is not None, "adjustment": adj if y2 is not None else None,
                        "points": [{"factor": float(f), "spend": None if sp is None else sp * f, "units": float(v), "low": float(l), "high": float(u),
                                    "adjusted_units": None if y2 is None else float(y2[i]),
                                    "value": None if price is None else float((v if y2 is None else y2[i]) * price)} for i, (f, v, l, u) in enumerate(zip(factors, y, lo, hi))]})
    return out


def _interp(c):
    f = np.array([p["factor"] for p in c["points"]])
    u = np.array([p["adjusted_units"] if c["adjusted"] else p["units"] for p in c["points"]])
    return f, u


def scenario(curve_list: list[dict], plan: dict, econ: dict) -> dict:
    """plan: {channel: new spend}. Holds cost per unit of activity and targeting pattern constant."""
    price = float(econ.get("value_per_unit") or 0) or None
    rows = []
    for c in curve_list:
        if not c["spend"]:
            continue
        new = float(plan.get(c["channel"], c["spend"]))
        if new < 0:
            raise ValueError("Spend cannot be negative.")
        f, u = _interp(c)
        x = new / c["spend"]
        now, then = float(np.interp(1, f, u)), float(np.interp(min(x, f[-1]), f, u))
        rows.append({"channel": c["channel"], "spend_now": c["spend"], "spend_new": new, "units_now": now, "units_new": then, "change_units": then - now,
                     "change_value": None if price is None else (then - now) * price, "capped": x > f[-1]})
    t = lambda k: sum(r[k] for r in rows)
    return {"rows": rows, "spend_now": t("spend_now"), "spend_new": t("spend_new"), "units_now": t("units_now"), "units_new": t("units_new"),
            "change_value": None if price is None else (t("units_new") - t("units_now")) * price,
            "note": "Above twice the current spend the curve is not extended." if any(r["capped"] for r in rows) else None}


def optimise(curve_list, budget: float, limits: dict, econ: dict, default_move=0.3) -> dict:
    """Move budget in small steps to wherever the next dollar returns most, inside the limits."""
    cs = [c for c in curve_list if c["spend"]]
    if not cs:
        raise ValueError("Spend is needed for at least one channel.")
    lo, hi = [], []
    for c in cs:
        l = limits.get(c["channel"]) or {}
        lo.append(c["spend"] * max(float(l.get("min", 1 - default_move)), 0)); hi.append(c["spend"] * min(float(l.get("max", 1 + default_move)), 2.0))
    lo, hi = np.array(lo), np.array(hi)
    if (hi < lo).any():
        raise ValueError("A channel's minimum is above its maximum.")
    if not lo.sum() - 1 <= budget <= hi.sum() + 1:
        raise ValueError(f"With these limits the budget must be between {lo.sum():,.0f} and {hi.sum():,.0f}.")
    x = lo.copy(); step = max(budget / 2000, 1.0)
    f_u = [_interp(c) for c in cs]
    val = lambda i, s: float(np.interp(s / cs[i]["spend"], *f_u[i]))
    cur = [val(i, x[i]) for i in range(len(cs))]
    while budget - x.sum() > step * 0.01:
        d = min(step, budget - x.sum())
        g = [(val(i, min(x[i] + d, hi[i])) - cur[i]) / max(min(d, hi[i] - x[i]), 1e-9) if hi[i] - x[i] > 1e-6 else -np.inf for i in range(len(cs))]
        i = int(np.argmax(g))
        if not np.isfinite(g[i]):
            break
        x[i] = min(x[i] + d, hi[i]); cur[i] = val(i, x[i])
    plan = {c["channel"]: float(v) for c, v in zip(cs, x)}
    return {"plan": plan, **scenario(curve_list, plan, econ)}


# ---------------------------------------------------------------- deep-dives
def cut(panel: Panel, result: dict, by: str, econ: dict, start=None, end=None, min_entities=30) -> dict:
    """Channel impact by an entity attribute. Spend is shared out by activity."""
    a = Attribution(panel, result, start, end)
    if by not in panel.attrs:
        raise ValueError(f"'{by}' is not in the {panel.level.upper()} dataset.")
    lab = panel.attrs[by].astype(str).to_numpy()
    vals, g = np.unique(lab, return_inverse=True)
    if len(vals) > 60:
        raise ValueError(f"'{by}' has {len(vals)} values. Pick a cut with 60 or fewer.")
    price = float(econ.get("value_per_unit") or 0) or None
    y = np.bincount(g, panel.values[result["spec"]["target"]][:, a.sl].sum(1), len(vals))
    n = np.bincount(g, minlength=len(vals))
    rows = []
    own = result["spec"]["family"] == "bayes_hier" and result["spec"]["group_by"] == by
    need = min_entities if panel.level == "hcp" else 5
    for j, name in enumerate(a.names):
        c = np.bincount(g, a.by_entity(j).sum(1), len(vals))
        if name in a.ch:
            act = np.bincount(g, panel.values[name][:, a.sl].sum(1), len(vals))
            reached = np.bincount(g, panel.values[name][:, a.sl].sum(1) > 0, len(vals))
        else:
            act = reached = np.zeros(len(vals))
        ov = (econ.get("spend") or {}).get(name)
        sp_tot = float(ov) if ov not in (None, "") else float(a.spend_t[name].sum()) if name in a.spend_t else None
        sp = act / act.sum() * sp_tot if sp_tot and act.sum() else None
        for i, v in enumerate(vals):
            sparse = reached[i] < need and name in a.ch
            rows.append({"channel": name, "group": str(v), "entities": int(n[i]), "reached": int(reached[i]), "sales": float(y[i]), "activity": float(act[i]),
                         "contribution": float(c[i]), "impact_pct": float(c[i] / y[i] * 100) if y[i] else None, "spend": None if sp is None else float(sp[i]),
                         "roi": float(c[i] * price / sp[i]) if price and sp is not None and sp[i] > 0 else None, "sparse": bool(sparse)})
    note = (f"Each {by} has its own response in this model, so differences reflect both activity and responsiveness." if own else
            f"This model uses one response for everyone, so differences by {by} come from how much activity each group gets and where it sits on the curve. To test whether response differs, run the segment test or a hierarchical model.")
    return {"by": by, "groups": [str(v) for v in vals], "rows": rows, "note": note, "own_response": own}


def segment_test(panel: Panel, spec: dict, by: str, outcome=None, progress=None) -> dict:
    """Fit the same model separately in each group and say plainly where the data is too thin."""
    from .features import subset
    from .model import fit
    lab = panel.attrs[by].astype(str).to_numpy()
    vals = np.unique(lab)
    if len(vals) > 12:
        raise ValueError(f"'{by}' has {len(vals)} values. The separate-model test allows up to 12.")
    rows, skipped = [], []
    base = {**spec, "holdout": 0}
    if base["family"] == "bayes_hier":
        base = {**base, "family": "bayes", "group_by": None}
    for k, v in enumerate(vals):
        m = lab == v
        if progress:
            progress(k / len(vals), f"Fitting {v}")
        sub = subset(panel, m)
        chs, small = [], []
        for c in base["channels"]:
            x = sub.values[c["name"]]
            (chs if (x.sum(1) > 0).sum() >= (30 if panel.level == "hcp" else 8) and np.ptp(x) > 0 else small).append(c)
        skipped += [{"group": str(v), "channel": c["name"], "why": "Too few entities with activity to estimate an effect."} for c in small]
        if m.sum() < (60 if panel.level == "hcp" else 12) or not chs:
            skipped.append({"group": str(v), "channel": None, "why": f"Only {int(m.sum())} entities, too few for a model."}); continue
        keep = {c["name"] for c in chs}
        r = fit(sub, {**base, "channels": chs, "interactions": [i for i in base.get("interactions") or [] if set(i) <= keep]}, None if outcome is None else outcome[m])
        a = Attribution(sub, r)
        y = float(sub.values[spec["target"]][:, a.sl].sum())
        for j, n in enumerate(a.names):
            e, d = a.point_draws(a.sums(j), j)
            lo, hi = _ci(d)
            rows.append({"group": str(v), "channel": n, "impact_pct": e / y * 100, "low": lo / y * 100, "high": hi / y * 100, "effect": float(r["beta"][0][j]), "evidence": evidence(e, lo, hi), "entities": int(m.sum())})
    return {"by": by, "rows": rows, "skipped": skipped}


def subtype_split(raw: pd.DataFrame, category: str, metric: str | None, spend: str | None, contribution: float, price=None) -> list[dict]:
    """Share a channel's contribution across its sub-types by activity. An allocation, not an estimate."""
    v = pd.to_numeric(raw[metric], errors="coerce") if metric else pd.Series(1.0, index=raw.index)
    k = raw[category].astype(object).where(raw[category].notna(), "Unknown").astype(str)
    a = v.groupby(k).sum()
    s = pd.to_numeric(raw[spend], errors="coerce").groupby(k).sum() if spend else None
    tot = a.sum() or 1.0
    return [{"group": g, "activity": float(a[g]), "share": float(a[g] / tot), "contribution": float(contribution * a[g] / tot),
             "spend": None if s is None else float(s[g]), "roi": float(contribution * a[g] / tot * price / s[g]) if price and s is not None and s[g] > 0 else None} for g in a.sort_values(ascending=False).index]
