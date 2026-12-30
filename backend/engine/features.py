"""Feature lab: treatments, transformation tests, correlations, outliers and grain advice.

The lab answers one question honestly: which adstock and saturation settings does the data
support for this channel, given everything else in the model, and how sure is it?"""
from __future__ import annotations

import copy
import itertools

import numpy as np
import pandas as pd

from . import transforms as tf
from .model import _Prepared, clean_spec
from .panel import Panel, build_design, channel_values

DEFAULT_GRID = {
    "alpha": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], "window": [1, 2, 3], "delay": [0],
    "saturation": {"power": [0.3, 0.4, 0.5, 0.6, 0.7, 0.85], "log": [0.5, 2.0, 8.0], "negex": [0.3, 0.8, 2.0], "none": [None]},
}
PARAM_OF = {"power": "p", "log": "k", "negex": "k", "hill": "c", "none": None}


# ---------------------------------------------------------------- treatments
def prepare(panel: Panel, cfg: dict) -> Panel:
    """Apply the feature step's manual treatments: extra events, capped outliers, merged channels."""
    p = copy.copy(panel)
    p.values, p.events, p.spend = dict(panel.values), dict(panel.events), dict(panel.spend)
    for e in cfg.get("custom_events") or []:
        a = p.periods.searchsorted(pd.Timestamp(e["start"]))
        b = p.periods.searchsorted(pd.Timestamp(e.get("end") or p.periods[-1]), side="right")
        v = np.zeros(len(p.periods)); v[a:b] = 1.0
        if not v.any():
            raise ValueError(f"The event '{e['name']}' falls outside the data.")
        p.events[e["name"]] = v
    for t in cfg.get("treatments") or []:
        n = t["variable"]
        if n not in p.values:
            continue
        x = p.values[n]
        if t["method"] == "cap":
            pct = float(t.get("percentile", 99.5))
            if not 50 < pct < 100:
                raise ValueError("The cap percentile must be between 50 and 100.")
            nz = x[x > 0]
            if nz.size:
                p.values[n] = np.minimum(x, np.percentile(nz, pct))
        elif t["method"] == "replace_period":
            i = int(p.periods.searchsorted(pd.Timestamp(t["period"])))
            if i >= len(p.periods):
                raise ValueError(f"{t['period']} is outside the data.")
            x = x.copy()
            near = [j for j in (i - 1, i + 1) if 0 <= j < x.shape[1]]
            x[:, i] = x[:, near].mean(1)
            p.values[n] = x
        else:
            raise ValueError(f"Unknown treatment '{t['method']}'.")
    for m in cfg.get("merged") or []:
        parts = [q for q in m["parts"] if q in p.values]
        if len(parts) < 2:
            raise ValueError(f"'{m['name']}' needs at least two channels to merge.")
        p.values[m["name"]] = sum(p.values[q] for q in parts)
        if all(q in p.spend for q in parts):
            p.spend[m["name"]] = sum(p.spend[q] for q in parts)
    return p


def subset(panel: Panel, mask: np.ndarray) -> Panel:
    p = copy.copy(panel)
    p.entities, p.attrs = panel.entities[mask], panel.attrs[mask]
    p.values = {k: v[mask] for k, v in panel.values.items()}
    p.spend = {}
    return p


# ---------------------------------------------------------------- transformation lab
def _residualiser(panel, spec, channel, outcome):
    """Outcome and a function mapping a transformed channel to its part not explained by the rest."""
    s = clean_spec(spec)
    d = build_design(panel, s, outcome)
    j = d.names.index(channel) if channel in d.names else None
    period = s["controls"]["seasonality"] == "period"
    keep = [i for i in range(len(d.names)) if i != j and not (period and d.kinds[i] == "control") and channel not in d.names[i].split(" x ")]
    w = d.size if s.get("weighted") and s.get("size") else None

    rw = np.sqrt((np.ones(d.y.shape[0]) if w is None else w / w.mean()))[:, None]

    def demean(x):                      # (E,T) with the entity / period effects of the spec removed
        if s["entity_effect"] != "none" and not period:
            return ((x - x.mean(1, keepdims=True)) * rw).ravel()
        return _Prepared(x[:, :, None], np.zeros(x.shape), "fixed" if s["entity_effect"] != "none" else "none", period, w).X[:, :, 0].ravel()

    O = np.stack([demean(d.X[:, :, i]) for i in keep], 1) if keep else np.zeros((d.y.size, 0))
    if O.shape[1]:
        sc = np.sqrt((O ** 2).mean(0)); sc[sc == 0] = 1
        Q, R = np.linalg.qr(O / sc)
        Q = Q[:, np.abs(np.diag(R)) > 1e-7 * np.abs(np.diag(R)).max()]
    else:
        Q = O
    y = demean(d.y)
    y = y - Q @ (Q.T @ y)

    def part(z):
        v = demean(z[:, d.sl])
        s0 = float(v @ v)
        v = v - Q @ (Q.T @ v)
        return v, s0
    return y, part, d


def _score(y, yy, part, z):
    v, s0 = part(z)
    vv = float(v @ v)
    if vv <= 1e-9 * max(s0, 1e-300):
        return None
    c = float(v @ y)
    return c / vv, (c * c / vv if c > 0 else 0.0) / yy


def _distance(r, cur):
    """How far a setting is from the current one. A straight line is only suggested when nothing else fits."""
    d = abs(r["alpha"] - cur["alpha"]) / 0.4 + abs(r["window"] - cur["window"]) / 4 + abs(r["delay"] - cur["delay"]) / 2
    if r["saturation"] != cur["saturation"]:
        d += 0.5 + (1.0 if r["saturation"] == "none" else 0.0)
    else:
        d += sum(abs(np.log(r["params"][k] / cur["params"][k])) for k in r["params"] if k in cur["params"])
    return round(d, 6)


def test_channel(panel: Panel, spec: dict, channel: str, outcome=None, grid: dict | None = None) -> dict:
    """Fit improvement for every combination of settings, holding the rest of the model as it is."""
    g = {**DEFAULT_GRID, **{k: v for k, v in (grid or {}).items() if v}}
    n = len(g["alpha"]) * len(g["window"]) * len(g["delay"]) * sum(len(v) for v in g["saturation"].values())
    if n > 1500:
        raise ValueError(f"This grid has {n:,} combinations. Keep it to 1,500 or fewer.")
    ch = next((c for c in spec["channels"] if c["name"] == channel), None)
    if ch is None:
        raise ValueError(f"{channel} is not in the model.")
    y, part, _ = _residualiser(panel, spec, channel, outcome)
    yy = float(y @ y)
    x = channel_values(panel, ch)
    rows, cache = [], {}

    def value(t):
        k = (t["alpha"], t["window"] if t["alpha"] else 0, t["delay"])
        if k not in cache:
            a = tf.adstock(x, *k)
            cache[k] = (a, tf.typical_level(a))
        a, ref = cache[k]
        return tf.saturate(a / (ref if t["scale"] == "typical" else 1.0), t["saturation"], t["params"])

    cur = tf.clean_transform(ch.get("transform"))
    seen = set()
    for al, w, dl in itertools.product(g["alpha"], g["window"], g["delay"]):
        for sat, vals in g["saturation"].items():
            for v in vals:
                prm = {} if v is None else {"c": v, "s": 1.5} if sat == "hill" else {PARAM_OF[sat]: v}
                t = tf.clean_transform({"alpha": al, "window": w if al else 0, "delay": dl, "saturation": sat, "params": prm})
                key = (al, t["window"], dl, sat, v)
                if key in seen:
                    continue
                seen.add(key)
                r = _score(y, yy, part, value(t))
                if r:
                    rows.append({**{k: t[k] for k in ("alpha", "window", "delay", "saturation", "params", "scale")}, "effect": r[0], "gain": r[1]})
    rc = _score(y, yy, part, value(cur))
    if not rows or rc is None:
        raise ValueError(f"{channel} has too little movement of its own in this window to test settings.")
    best = max(rows, key=lambda r: r["gain"])
    N = y.size
    E = panel.shape[0]
    # Likelihood-ratio distance; effective sample trimmed for the within-entity serial dependence.
    def gap(gn):
        return N * np.log((1 - gn) / (1 - max(best["gain"], rc[1])))
    for r in rows:
        r["near_best"] = bool(best["gain"] > 0 and gap(r["gain"]) < 5.99 and r["effect"] > 0)
        r["relative"] = r["gain"] / best["gain"] if best["gain"] > 0 else 0.0
    near = [r for r in rows if r["near_best"]]
    cur_near = bool(rc[0] > 0 and gap(rc[1]) < 5.99)
    if best["gain"] <= 0 or N * -np.log(1 - best["gain"]) < 5.99:
        verdict, rec = "no_signal", cur
        text = "No setting gives this channel a clear positive effect. The data cannot choose a transformation, so use judgement and expect a wide range."
    elif cur_near:
        verdict, rec = "keep", cur
        text = f"Your current setting fits as well as the best one tested. {len(near)} of {len(rows)} settings cannot be told apart."
    else:
        pick = min(near, key=lambda r: (_distance(r, cur), -r["gain"]))
        verdict, rec = "change", {k: pick[k] for k in tf.DEFAULT_TRANSFORM}
        text = (f"The current setting fits measurably worse than the best one. "
                + ("One setting stands out." if len(near) == 1 else f"{len(near)} of {len(rows)} settings are about as good as the best, so the closest one to your current setting is recommended."))
    rng = lambda k: [min(r[k] for r in near), max(r[k] for r in near)] if near else None
    # heatmap: decay x saturation, best over window and delay
    cols = [(s, v) for s, vals in g["saturation"].items() for v in vals]
    heat = []
    for al in g["alpha"]:
        for s, v in cols:
            m = [r for r in rows if r["alpha"] == al and r["saturation"] == s and (v is None or abs(r["params"][PARAM_OF[s]] - v) < 1e-9)]
            if m:
                b = max(m, key=lambda r: r["gain"])
                heat.append({"alpha": al, "saturation": s, "value": v, "relative": b["relative"], "near_best": b["near_best"], "window": b["window"], "delay": b["delay"],
                             "positive": b["effect"] > 0})
    return {"channel": channel, "tested": len(rows), "entities": E, "best": best, "current": {**cur, "effect": rc[0], "gain": rc[1], "near_best": cur_near,
            "relative": rc[1] / best["gain"] if best["gain"] > 0 else 0}, "recommended": rec, "verdict": verdict, "text": text,
            "near_best_count": len(near), "alpha_range": rng("alpha"), "window_range": rng("window"), "heat": heat,
            "saturations_near_best": sorted({r["saturation"] for r in near}), "top": sorted(rows, key=lambda r: -r["gain"])[:12]}


def recommend_all(panel, spec, outcome=None, grid=None, progress=None, passes=2) -> dict:
    """Coordinate search over channels. Settings the data cannot improve on are left alone."""
    s = copy.deepcopy(spec)
    out = {}
    k, total = 0, passes * len(s["channels"])
    for q in range(passes):
        moved = False
        for ch in s["channels"]:
            r = test_channel(panel, s, ch["name"], outcome, grid)
            k += 1
            if progress:
                progress(k / total, f"Testing {ch['name']}")
            if r["verdict"] == "change":
                ch["transform"] = r["recommended"]; moved = True
            out[ch["name"]] = {**r, "started_from": out.get(ch["name"], {}).get("started_from", r["current"])}
            if r["verdict"] == "keep" and q:
                out[ch["name"]]["verdict"] = "change" if tf.clean_transform(ch["transform"]) != {k: out[ch["name"]]["started_from"][k] for k in tf.DEFAULT_TRANSFORM} else "keep"
        if not moved:
            break
    for v in out.values():
        if v["verdict"] == "change":                # the last pass started from the new setting, so say what changed overall
            k = v["near_best_count"]
            v["text"] = "The current setting fits measurably worse than this one. " + ("No other setting tested fits as well." if k <= 1 else f"{k} of {v['tested']} settings fit about as well, so this is the closest of them to your current one.")
    return {"channels": out, "transforms": {c["name"]: tf.clean_transform(c.get("transform")) for c in s["channels"]}}


def preview(panel: Panel, ch: dict, entity: str | None = None) -> dict:
    """What one transform does: the pulse, the curve and an actual entity's history."""
    t = tf.clean_transform(ch.get("transform"))
    x = channel_values(panel, ch)
    a = tf.adstock(x, t["alpha"], t["window"], t["delay"])
    ref = tf.typical_level(a) if t["scale"] == "typical" else 1.0
    z = tf.saturate(a / ref, t["saturation"], t["params"])
    if entity is None or entity not in panel.entities:
        i = int(np.argmax((x > 0).mean(1) * x.std(1)))
    else:
        i = int(np.where(panel.entities == entity)[0][0])
    pulse = tf.adstock(np.eye(1, 10), t["alpha"], t["window"], t["delay"])[0]
    nz = a[a > 0]
    hi = float(np.percentile(nz, 99)) if nz.size else 1.0
    xs = np.linspace(0, hi, 41)
    ys = tf.saturate(xs / ref, t["saturation"], t["params"])
    qs = np.percentile(nz, [25, 50, 75, 90]).tolist() if nz.size else [0] * 4
    top = float(ys[-1]) or 1.0
    m50 = float(np.interp(qs[1], xs, ys)) / top
    return {"entity": str(panel.entities[i]), "periods": [str(p.date()) for p in panel.periods], "raw": x[i].tolist(), "adstocked": a[i].tolist(), "transformed": z[i].tolist(),
            "pulse": pulse.tolist(), "curve": [{"x": float(p), "y": float(q) / top} for p, q in zip(xs, ys)], "typical": ref, "percentiles": qs,
            "share_active": float((x > 0).mean()), "median_position": m50, "text": tf.describe(t), "carry_share": float(1 - pulse[t["delay"]] / pulse.sum()) if pulse.sum() else 0.0}


# ---------------------------------------------------------------- correlations, outliers, grain
def correlations(panel: Panel, channels: list[dict], target: str) -> dict:
    """Pooled and within-entity correlation with the outcome, plus channel-to-channel overlap."""
    y = panel.values[target]
    yw = y - y.mean(1, keepdims=True)
    def corr(a, b):
        a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
        d = np.sqrt((a @ a) * (b @ b))
        return float(a @ b / d) if d > 0 else None
    rows, Z = [], []
    for ch in channels:
        x = channel_values(panel, ch)
        z, _ = tf.apply(x, tf.clean_transform(ch.get("transform")))
        xw, zw = x - x.mean(1, keepdims=True), z - z.mean(1, keepdims=True)
        rows.append({"channel": ch["name"], "raw": corr(x, y), "transformed": corr(z, y), "raw_within": corr(xw, yw), "transformed_within": corr(zw, yw)})
        Z.append(zw)
    M = [[corr(a, b) for b in Z] for a in Z]
    return {"with_outcome": rows, "names": [c["name"] for c in channels], "matrix": M}


def outliers(panel: Panel, names: list[str]) -> list[dict]:
    out = []
    for n in names:
        x = panel.values[n]
        tot = x.sum(0)
        for i in range(1, len(tot) - 1):        # a single period far from both neighbours; flighting is not an error
            near = np.array([tot[i - 1], tot[i + 1]])
            if near.min() > 0 and (tot[i] > 1.8 * near.max() or tot[i] < 0.5 * near.min()):
                out.append({"variable": n, "type": "period", "period": str(panel.periods[i].date()), "value": float(tot[i]), "typical": float(near.mean()),
                            "text": f"{panel.periods[i]:%b %Y} is {tot[i] / near.mean():.1f} times the periods on either side."})
        nz = x[x > 0]
        if nz.size > 50:
            q = np.percentile(nz, 99.5)
            # a big market is always big, and that is not an error: the value must also be far from what its own entity usually does
            own = np.nanmedian(np.where(x > 0, x, np.nan), axis=1, keepdims=True) if (x > 0).any(1).all() else np.array([[np.median(r[r > 0]) if (r > 0).any() else np.inf] for r in x])
            odd = (x > 10 * np.percentile(nz, 95)) & (x > 10 * own)
            if odd.any():
                out.append({"variable": n, "type": "extreme", "period": None, "value": float(nz.max()), "typical": float(np.percentile(nz, 95)), "cap": float(q),
                            "text": f"The largest value ({nz.max():,.0f}) is {nz.max() / np.percentile(nz, 95):.1f} times the 95th percentile. Capping at the 99.5th percentile would change {(x > q).sum():,} of {x.size:,} values."})
    return out


def variation(panel: Panel, ch: str) -> dict:
    x = panel.values[ch]
    w = x - x.mean(1, keepdims=True)
    tot = float(((x - x.mean()) ** 2).sum()) or 1.0
    w2 = w - w.mean(0)
    return {"channel": ch, "active_share": float((x > 0).mean()), "entities_reached": float((x.sum(1) > 0).mean()), "within_share": float((w ** 2).sum() / tot),
            "local_share": float((w2 ** 2).sum() / max((w ** 2).sum(), 1e-300)), "periods_active": int((x.sum(0) > 0).sum())}


def level_advice(panels: dict[str, Panel], native: dict[str, list[str]], objective: str = "") -> list[dict]:
    """Rate each available level on the four PRD criteria, channel by channel."""
    out = []
    for lev, p in panels.items():
        for ch in native[lev]:
            v = variation(p, ch)
            E, T = p.shape
            other = lev == "dma" and "hcp" in panels and ch in panels["hcp"].values
            r = {"availability": "pass" if not other else "review",
                 "variation": "pass" if v["local_share"] > 0.3 and v["within_share"] > 0.05 else "review" if v["local_share"] > 0.05 else "fail",
                 "reliability": "pass" if v["periods_active"] >= 12 and v["active_share"] > 0.02 else "review" if v["periods_active"] >= 6 else "fail",
                 "decision": "pass"}
            pts = {"pass": 2, "review": 1, "fail": 0}
            out.append({"level": lev, "channel": ch, **{k: v[k] for k in ("active_share", "entities_reached", "local_share", "periods_active")}, "ratings": r,
                        "score": sum(pts[x] for x in r.values()), "rows": E * T,
                        "why": ("Rolled up from HCP data, so detail is lost here. " if other else "Recorded at this level. ") +
                               ("Moves differently across entities, which is what lets a model separate it." if r["variation"] == "pass" else
                                "Mostly moves everywhere at the same time, so its effect is hard to separate from trend and season.")})
    return out
