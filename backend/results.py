"""Read-side views shared by the API and the agents."""
from __future__ import annotations

from sqlalchemy import select

from . import benchmarks
from . import workflow as W
from .db import Build, Run
from .engine import outputs as O
from .engine import score as S


def context(w) -> dict:
    c = w.config["setup"]
    chans = {x["name"] for st in w.config["features"]["stages"].values() for x in st["channels"]}
    alias = {}
    for n in chans:
        alias[n.lower()] = n
    for v in w.config["review"]["variables"]:
        if v.get("channel") and v["use"] and v["name"] in chans:
            alias.setdefault(v["channel"].lower(), v["name"])
    fix = lambda n: alias.get(str(n).lower().replace(" ", "_"), n)
    return {"profile": [{**p, "channel": fix(p["channel"])} for p in c["profile"]], "promo_low": c.get("promo_low"), "promo_high": c.get("promo_high"),
            "kbqs": [{**k, "channels": [fix(x) for x in k.get("channels") or []]} for k in c["kbqs"]]}


def run_view(s, w, r: Run, full=False, start=None, end=None) -> dict:
    """Scores and impact are worked out live, so context, spend and weights always apply."""
    d = {"id": r.id, "name": r.name, "source": r.source, "author": r.author, "why": r.why, "status": r.status, "error": r.error, "created_at": r.created_at.isoformat() + "Z",
         "final": w.final_run_id == r.id, "current_data": r.build_id == w.build_id, "recipe": r.recipe, "archived": r.archived}
    if r.status != "done":
        return d
    st, _ = W.stages_of(s, r)
    summ = O.summary(st, W.econ(w), start, end)
    ch = [x["channel"] for x in summ["rows"] if x["kind"] == "channel"]
    ranges = benchmarks.view(s, ch, w.config["model"]["benchmark"])["ranges"]
    ctx = context(w)
    # each stage is judged on its own diagnostics; business and benchmark checks look at the whole answer
    per = [S.score(res, summ, ctx, ranges, w.config["model"]["weights"], r.overrides) for _, res in st]
    sc = per[0]
    if len(per) > 1:
        checks = []
        for (p, _), q in zip(st, per):
            for c in q["components"]["statistical"]["checks"]:
                if c["id"] != "evidence" or p.level == st[0][0].level:
                    checks.append({**c, "name": c["name"] + (f" ({'HCP' if p.level == 'hcp' else 'market'})" if c["id"] != "evidence" else ""), "id": c["id"] if c["id"] == "evidence" else f"{c['id']}_{p.level}"})
        for c in checks:
            o = (r.overrides or {}).get(c["id"])
            if o and o.get("rating") in S.PTS:
                c.update(system_rating=c["rating"], rating=o["rating"], points=S.PTS[o["rating"]], note=o.get("note"))
        cp = sc["components"]["statistical"]
        cp["checks"] = checks
        use = [c["points"] for c in checks if c["rating"] != "na"]
        cp["score"] = round(100 * sum(use) / len(use), 1)
        cp["assessed"], cp["of"] = len(use), len(checks)
        live = [v for v in sc["components"].values() if v["score"] is not None and v["weight"] > 0]
        sc["total"] = round(sum(v["score"] * v["weight"] for v in live) / sum(v["weight"] for v in live), 1) if live else None
    d.update(score=sc, summary=summ if full else {k: summ[k] for k in ("promotion_pct", "baseline_pct", "total_sales", "period")} | {"rows": [{k: x[k] for k in ("channel", "kind", "level", "impact_pct", "impact_low", "impact_high", "roi", "evidence")} for x in summ["rows"]]})
    d["stages"] = [{k: v for k, v in res.items() if k not in ("beta_draws",)} if full else {"spec": {"family": res["spec"]["family"], "level": res["spec"]["level"], "entity_effect": res["spec"]["entity_effect"], "residual_of": res["spec"]["residual_of"]}, "metrics": res["metrics"]} for _, res in st]
    return d


def runs(s, w, include_archived=False) -> list[Run]:
    q = select(Run).where(Run.workflow_id == w.id).order_by(Run.created_at.desc())
    return [r for r in s.scalars(q) if include_archived or not r.archived]


def leaderboard(s, w) -> list[dict]:
    v = [run_view(s, w, r) for r in runs(s, w)]
    return sorted(v, key=lambda x: (x["status"] != "done", -((x.get("score") or {}).get("total") or 0)))


def final_or_best(s, w, run_id=None) -> Run:
    rid = run_id or w.final_run_id
    r = s.get(Run, rid) if rid else None
    if r is None or r.workflow_id != w.id or r.status != "done":
        raise ValueError("Choose a final model in Models first.")
    return r


def build_info(s, w) -> dict | None:
    b = s.get(Build, w.build_id) if w.build_id else None
    return None if b is None else {"id": b.id, "created_at": b.created_at.isoformat() + "Z", **b.info}


CANDIDATES = [
    ("OLS, fixed effects", {"family": "ols"}, "The plain reference: compares each entity with itself over time."),
    ("Positive OLS", {"family": "nnls"}, "The same comparison with effects held at zero or above."),
    ("Ridge", {"family": "ridge"}, "Steadier when channels move together."),
    ("Elastic net", {"family": "enet"}, "Drops channels the data does not support."),
    ("Bayesian", {"family": "bayes"}, "Full ranges, and uses your expected impacts as priors where you gave them."),
    ("Bayesian hierarchical", {"family": "bayes_hier"}, "A separate response for each segment, sharing strength between them."),
    ("OLS, random effects", {"family": "ols", "entity_effect": "random"}, "Also uses differences between entities, which adds evidence and some risk of bias."),
    ("OLS, period effects", {"family": "ols", "seasonality": "period"}, "Removes everything that hits all entities in the same period, the strictest control for season and market events."),
    ("OLS with sales carryover", {"family": "ols", "carryover": True}, "Adds last period's sales, for brands where prescribing persists."),
]


def candidate_recipes(w, names=None) -> list[tuple[str, dict, str]]:
    prior = {p["channel"]: p for p in context(w)["profile"]}
    st = w.config["features"]["stages"]
    out = []
    for name, o, why in CANDIDATES:
        o = dict(o)
        if name == "OLS, period effects" and st and all(x["controls"]["seasonality"] == "period" for x in st.values() if x["enabled"]):
            name, why, o = "OLS, straight trend", "Replaces the period effects with one straight trend, to show how much the result relies on them.", {"family": "ols", "seasonality": "none", "trend": "linear"}
        if names and name not in names:
            continue
        season, carry = o.pop("seasonality", None), o.pop("carryover", None)
        trend = o.pop("trend", None)
        rec = W.recipe(w, **o)
        if o["family"] == "bayes_hier":
            ok = False
            for sp in rec["stages"]:
                g = next((c for c in ("segment", "decile", "specialty", "region") if c in (w.config["features"]["stages"][sp["level"]].get("attributes") or [])), None)
                if g:
                    sp["group_by"] = g; ok = True
                else:
                    sp["family"] = "bayes"
            if not ok:
                continue
        for sp in rec["stages"]:
            if season:
                sp["controls"]["seasonality"] = season
            if trend:
                sp["controls"]["trend"] = trend
            if carry:
                sp["controls"]["carryover"] = True
            if sp["family"].startswith("bayes"):
                sp["priors"] = priors_from_profile(sp, prior)
                sp["params"] = {"draws": 1000, "tune": 1000, "chains": 4, "seed": 42, "pool_sd": 0.5}
        out.append((name, rec, why))
    return out


def priors_from_profile(spec, prior) -> dict:
    p = {}
    for c in spec["channels"]:
        q = prior.get(c["name"])
        if q and q.get("impact_low") not in (None, "") and q.get("impact_high") not in (None, ""):
            lo, hi = float(q["impact_low"]), float(q["impact_high"])
            mid = max((lo + hi) / 2, 0.1)
            p[c["name"]] = {"dist": "lognormal", "impact_pct": mid, "rel_sd": max(round((hi - lo) / 2 / mid, 2), 0.5), "source": "expected impact in Setup"}
    return p
