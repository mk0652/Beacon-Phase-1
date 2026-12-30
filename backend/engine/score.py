"""Model score: statistical, business explainability and benchmark components.

Expectations and benchmarks are used to judge a model. They never change its coefficients."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

DEFAULT_WEIGHTS = {"statistical": 40, "business": 30, "benchmark": 30}
PTS = {"pass": 1.0, "review": 0.5, "fail": 0.0}


def _c(id_, name, rating, detail, points=None):
    return {"id": id_, "name": name, "rating": rating, "detail": detail, "points": PTS.get(rating) if points is None else float(points)}


def _band(v, good, ok, higher=True):
    if v is None:
        return "na"
    if not higher:
        v, good, ok = -v, -good, -ok
    return "pass" if v >= good else "review" if v >= ok else "fail"


def statistical(result, table) -> list[dict]:
    m, out = result["metrics"], []
    if m.get("holdout_r2") is not None and m.get("holdout_r2_naive") is not None:
        skill = 1 - (1 - m["holdout_r2"]) / max(1 - m["holdout_r2_naive"], 1e-9)
        out.append(_c("holdout", "Predicts unseen periods", _band(skill, 0.1, 0.0),
                      f"On the held-out periods the error is {abs(skill) * 100:.0f}% {'lower' if skill >= 0 else 'higher'} than simply repeating each entity's average.", np.clip(0.5 + skill, 0, 1)))
        if m.get("holdout_mape_total") is not None:
            e = m["holdout_mape_total"]
            out.append(_c("holdout_total", "National total in unseen periods", _band(e, 5, 10, False), f"Average error {e:.1f}%.", np.clip(1 - e / 15, 0, 1)))
    out.append(_c("fit", "Fit to the national trend", _band(m.get("r2_total"), 0.8, 0.6), f"R² {m['r2_total']:.2f} on period totals, {m['r2']:.2f} across all rows.", np.clip(m["r2_total"], 0, 1)))
    ev = [r["evidence"] for r in table if r["kind"] == "channel"]
    s = np.mean([{"strong": 1, "moderate": 0.6, "weak": 0}[e] for e in ev]) if ev else 0
    out.append(_c("evidence", "Strength of evidence", _band(s, 0.7, 0.4), f"{ev.count('strong')} strong, {ev.count('moderate')} moderate, {ev.count('weak')} weak channel effects.", s))
    v = m.get("max_vif")
    out.append(_c("overlap", "Channels can be told apart", _band(v, 5, 10, False), f"Highest variance inflation {v:.1f}. Above 10 means channels move together."))
    a = abs(m.get("resid_autocorr") or 0)
    out.append(_c("autocorr", "No pattern left in errors", _band(a, 0.2, 0.4, False), f"Correlation between neighbouring errors {m.get('resid_autocorr', 0):.2f}."))
    if m.get("max_rhat"):
        ok = m["max_rhat"] < 1.01 and m["min_ess"] >= 400
        out.append(_c("sampler", "Sampler settled", "pass" if ok else "review" if m["max_rhat"] < 1.05 else "fail", f"R-hat {m['max_rhat']:.3f}, smallest effective sample {m['min_ess']:.0f}."))
    return out


def business(result, summary, context) -> list[dict]:
    """context: {profile: [{channel, direction, impact_low, impact_high, trend}], promo_low, promo_high, kbqs: [{text, channels, needs}]}"""
    rows = {r["channel"]: r for r in summary["rows"] if r["kind"] == "channel"}
    prof = {p["channel"]: p for p in context.get("profile") or [] if p.get("channel") in rows}
    out = []
    neg = [n for n, r in rows.items() if r["contribution"] <= 0 and (prof.get(n) or {}).get("direction", "positive") != "negative"]
    unsure = [n for n, r in rows.items() if n not in neg and r["low"] < 0]
    out.append(_c("direction", "Direction", "fail" if neg else "review" if unsure else "pass",
                  f"No positive effect: {', '.join(neg)}." if neg else f"Positive, but the range includes zero: {', '.join(unsure)}." if unsure else "Every channel adds sales, and no range crosses zero."))
    mid = {}
    for n, p in prof.items():
        lo, hi = p.get("impact_low"), p.get("impact_high")
        if lo not in (None, "") and hi not in (None, ""):
            mid[n] = (float(lo) + float(hi)) / 2
    if len(mid) >= 3:
        k = list(mid)
        rho = float(spearmanr([mid[n] for n in k], [rows[n]["impact_pct"] for n in k]).statistic)
        rho = 0.0 if np.isnan(rho) else rho
        out.append(_c("ranking", "Ranking", _band(rho, 0.6, 0.2), f"Order of channels agrees with expectations at {rho:.2f} (1 is the same order)."))
        off = [n for n in k if not float(prof[n]["impact_low"]) * 0.5 <= rows[n]["impact_pct"] <= float(prof[n]["impact_high"]) * 1.5]
        ins = sum(float(prof[n]["impact_low"]) <= rows[n]["impact_pct"] <= float(prof[n]["impact_high"]) for n in k)
        out.append(_c("size", "Size of effects", "pass" if ins >= 0.7 * len(k) else "review" if len(off) <= len(k) / 2 else "fail",
                      f"{ins} of {len(k)} channels fall inside the expected range." + (f" Furthest away: {', '.join(off)}." if off else "")))
    else:
        out.append(_c("ranking", "Ranking", "na", "Give an expected impact range for at least three channels to check this."))
    tr = {n: p["trend"] for n, p in prof.items() if p.get("trend") in ("rising", "falling", "stable")}
    if tr:
        bad = []
        for n, want in tr.items():
            s = np.asarray(summary["series"]["components"][n]); h = len(s) // 2
            ch = (s[h:].mean() / s[:h].mean() - 1) if s[:h].mean() > 0 else 0
            got = "rising" if ch > 0.05 else "falling" if ch < -0.05 else "stable"
            if got != want:
                bad.append(f"{n} is {got}, expected {want}")
        out.append(_c("trend", "Trend", "pass" if not bad else "review" if len(bad) <= len(tr) / 2 else "fail", "; ".join(bad) + "." if bad else "Contributions move the way you expected."))
    else:
        out.append(_c("trend", "Trend", "na", "No expected trend was given for any channel."))
    lo, hi, pr = context.get("promo_low"), context.get("promo_high"), summary["promotion_pct"]
    if lo not in (None, "") and hi not in (None, ""):
        lo, hi = float(lo), float(hi)
        out.append(_c("split", "Split of promotion and baseline", "pass" if lo <= pr <= hi else "review" if lo * 0.7 <= pr <= min(hi * 1.3, 100) else "fail", f"Promotion explains {pr:.0f}% of sales. You expected {lo:.0f}% to {hi:.0f}%."))
    else:
        out.append(_c("split", "Split of promotion and baseline", "fail" if pr > 90 or pr < 0 else "na", f"Promotion explains {pr:.0f}% of sales. Give an expected range to check it."))
    kb = [k for k in context.get("kbqs") or [] if k.get("channels")]
    if kb:
        miss = [k for k in kb if not set(k["channels"]) <= set(rows)]
        weak = [k for k in kb if k not in miss and any(rows[c]["evidence"] == "weak" for c in k["channels"])]
        out.append(_c("kbq", "Answers the business questions", "pass" if not miss and not weak else "fail" if len(miss) > len(kb) / 2 else "review",
                      f"{len(kb) - len(miss) - len(weak)} of {len(kb)} questions have every channel they need with at least moderate evidence."))
    else:
        out.append(_c("kbq", "Answers the business questions", "na", "Link the business questions to channels in Setup to check this."))
    return out


def benchmark(summary, ranges: dict) -> list[dict]:
    """ranges: {channel: {low, mid, high, n}} of short-term ROI."""
    out = []
    for r in summary["rows"]:
        b = ranges.get(r["channel"])
        if r["kind"] != "channel" or not b or r["roi"] is None:
            continue
        inside = b["low"] <= r["roi"] <= b["high"]
        near = b["low"] / 2 <= r["roi"] <= b["high"] * 2
        out.append(_c(f"bench_{r['channel']}", r["channel"], "pass" if inside else "review" if near else "fail",
                      f"ROI {r['roi']:.1f} against {b['low']:.1f} to {b['high']:.1f} in {b['n']} benchmark results."))
    return out


def score(result, summary, context, ranges=None, weights=None, overrides=None) -> dict:
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    parts = {"statistical": statistical(result, summary["rows"]), "business": business(result, summary, context), "benchmark": benchmark(summary, ranges or {})}
    comp = {}
    for k, checks in parts.items():
        for c in checks:
            o = (overrides or {}).get(c["id"])
            if o and o.get("rating") in ("pass", "review", "fail"):
                c.update(system_rating=c["rating"], rating=o["rating"], points=PTS[o["rating"]], note=o.get("note"))
        used = [c for c in checks if c["rating"] != "na"]
        comp[k] = {"weight": float(w[k]), "score": round(100 * float(np.mean([c["points"] for c in used])), 1) if used else None, "checks": checks,
                   "assessed": len(used), "of": len(checks)}
    live = {k: v for k, v in comp.items() if v["score"] is not None and v["weight"] > 0}
    tot = sum(v["weight"] for v in live.values())
    total = round(sum(v["score"] * v["weight"] for v in live.values()) / tot, 1) if tot else None
    missing = [k for k, v in comp.items() if v["score"] is None and v["weight"] > 0]
    return {"total": total, "components": comp, "missing": missing,
            "note": None if not missing else f"No {' or '.join(missing)} evidence is available, so the other components carry the full weight."}
