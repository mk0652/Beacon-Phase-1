"""Tools the agents can use. They read, calculate and fit; the only way to change the
workflow is propose_changes, which a person then accepts, edits or rejects."""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd

from .. import benchmarks, results
from .. import workflow as W
from ..data.ingest import KINDS, ROLES, role_from_name
from ..db import Run, uid
from ..engine import features as F
from ..engine import model as M
from ..engine import outputs as O
from ..engine import transforms as tf


def _r(x, k=4):
    """Round and drop long arrays so the model sees numbers it can use."""
    if isinstance(x, dict):
        return {a: _r(b, k) for a, b in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(b, k) for b in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(f"{x:.{k}g}")
    return x


def _obj(props, required=None):
    return {"type": "object", "properties": props, "required": list(props) if required is None else required, "additionalProperties": False}


S_, N_, B_ = {"type": "string"}, {"type": "number"}, {"type": "boolean"}


class Tools:
    def __init__(self, s, w, stage: str, author: str, progress=None):
        self.s, self.w, self.stage, self.author = s, w, stage, author
        self.items: list[dict] = []
        self.summary = ""
        self.progress = progress or (lambda *_: None)

    # ---- reading
    def get_context(self):
        c = self.w.config
        return {"setup": c["setup"], "data_review": {k: v for k, v in c["review"].items() if k != "variables"}, "features": c["features"], "model_settings": c["model"],
                "reporting": c["outputs"], "stage_status": self.w.status, "final_model": next((r.name for r in results.runs(self.s, self.w) if r.id == self.w.final_run_id), None)}

    def list_files(self):
        return [{"name": f.name, "rows": f.rows, "config": f.config, "issues": f.profile["issues"], "date_range": f.profile["date_range"], "grain": f.profile["grain"],
                 "columns": [{k: v for k, v in c.items() if k in ("name", "dtype", "missing", "distinct", "min", "max", "total")} for c in f.profile["columns"]]} for f in W.files(self.s, self.w)]

    def preview_file(self, file: str, column: str):
        f = next((f for f in W.files(self.s, self.w) if f.name == file), None)
        if not f:
            raise ValueError(f"No file named '{file}'.")
        df = W.read_blob(f.blob)
        if column not in df:
            raise ValueError(f"No column '{column}'. Columns: {', '.join(df.columns)}")
        role = f.config["columns"][column]["role"]
        if role in ("hcp_id", "row_id") or any(w in column.lower() for w in ("name", "email", "phone", "address")) and role not in ("dma_name", "channel_name") \
                or role_from_name(column)[0] in ("hcp_id", "row_id", "event_name") or role not in ("dma_id", "dma_name", "date") and not pd.api.types.is_numeric_dtype(df[column]) and df[column].nunique() > 200:
            v = df[column].dropna().astype(str)
            return {"note": "Values are hidden because this column may identify people or records.", "distinct": int(v.nunique()), "typical_length": int(v.str.len().median()) if len(v) else 0}
        vc = df[column].value_counts(dropna=False).head(30)
        return {"values": [{"value": None if pd.isna(k) else str(k), "rows": int(n)} for k, n in vc.items()], "distinct": int(df[column].nunique())}

    def dataset_summary(self):
        b = results.build_info(self.s, self.w)
        if not b:
            return {"built": False, "variables_on_offer": W.catalogue(self.s, self.w)}
        ps = W.panels(self.s, self.w.build_id)
        lv = {}
        for k, p in ps.items():
            m = b["meta"][k]
            per = [str(x.date()) for x in p.periods]
            lv[k] = {"entities": len(p.entities), "first_period": per[0], "last_period": per[-1], "periods": len(per), "attributes": {a: sorted(p.attrs[a].astype(str).unique())[:12] if p.attrs[a].nunique() <= 12 else f"{p.attrs[a].nunique()} values" for a in p.attrs},
                     "events": m["events"], "national_totals_by_period": {n: [float(f"{v:.5g}") for v in p.values[n].sum(0)] for n in m["measures"]}, "channel_variation": [F.variation(p, c) for c in m["channels"]]}
        return _r({"built": True, "variables": self.w.config["review"]["variables"], "reconciliation": [{k: r[k] for k in ("level", "variable", "source_total", "in_dataset", "difference_pct", "status")} for r in b["reconciliation"]],
                   "cleaning": b["steps"], "notes": b["notes"], "levels": lv}, 5)

    def data_checks(self):
        ps = W.prepared(self.s, self.w.build_id, self.w.config["features"])
        f = self.w.config["features"]
        nat = {k: results.build_info(self.s, self.w)["meta"][k]["native"] for k in ps}
        return _r({"level_advice": F.level_advice(ps, {k: [n for n in nat[k] if n not in results.build_info(self.s, self.w)["meta"][k]["sales"]] for k in ps}),
                   "outliers": {k: F.outliers(ps[k], [c["name"] for c in st["channels"] if c["use"]]) for k, st in f["stages"].items() if k in ps},
                   "correlations": {k: F.correlations(ps[k], [c for c in st["channels"] if c["use"]], f["target"]) for k, st in f["stages"].items() if k in ps}}, 3)

    # ---- features
    def _spec(self, level):
        rec = W.recipe(self.w, family="ols")
        ps = W.prepared(self.s, self.w.build_id, rec["features"])
        sp = next((x for x in rec["stages"] if x["level"] == level), None)
        if not sp:
            raise ValueError(f"There is no {level} model in the current choices.")
        oc = None
        if sp.get("residual_of"):
            h = M.fit(ps["hcp"], {**rec["stages"][0], "holdout": 0})
            oc = W.outcome_for(ps, sp, [h])
        return ps[level], sp, oc

    def test_transform(self, level: str, channel: str, transforms: list):
        p, sp, oc = self._spec(level)
        y, part, _ = F._residualiser(p, sp, channel, oc)
        ch = next((c for c in sp["channels"] if c["name"] == channel), None)
        if not ch:
            raise ValueError(f"{channel} is not a chosen channel.")
        from ..engine.panel import channel_values
        x, yy, out = channel_values(p, ch), float(y @ y), []
        for t in [ch["transform"], *transforms[:20]]:
            z, _ = tf.apply(x, tf.clean_transform(t))
            r = F._score(y, yy, part, z)
            out.append({"transform": tf.clean_transform(t), "effect_sign": None if r is None else "positive" if r[0] > 0 else "negative", "share_of_remaining_variance_explained_pct": None if r is None else r[1] * 100})
        return _r({"note": "The first row is the current setting. Compare rows by share explained.", "rows": out})

    def recommend_transforms(self, level: str):
        p, sp, oc = self._spec(level)
        r = F.recommend_all(p, sp, oc, self.w.config["features"].get("grid") or None)
        keep = ("verdict", "text", "tested", "near_best_count", "alpha_range", "window_range", "saturations_near_best", "recommended")
        return _r({n: {**{k: v[k] for k in keep}, "started_from": {k: v["started_from"][k] for k in tf.DEFAULT_TRANSFORM}} for n, v in r["channels"].items()}, 3)

    # ---- models
    def list_models(self):
        return _r([{k: v for k, v in r.items() if k in ("name", "why", "status", "error", "final", "current_data", "score", "summary", "stages")} for r in results.leaderboard(self.s, self.w)][:12], 3)

    def fit_models(self, models: list):
        """models: [{name, why, family, entity_effect, holdout, params, controls, group_by, drop_channels, transforms, residual, priors}]"""
        if len(models) > 8:
            raise ValueError("Fit at most 8 models in one call.")
        out = []
        for i, m in enumerate(models):
            self.progress(0.3 + 0.5 * i / len(models), f"Fitting {m['name']}")
            try:
                r = fit_from_request(self.s, self.w, m, "agent", "AI agent")
                self.s.commit()
                out.append({k: v for k, v in results.run_view(self.s, self.w, r).items() if k in ("name", "status", "error", "score", "summary", "stages")})
            except ValueError as e:
                out.append({"name": m.get("name"), "status": "failed", "error": str(e)})
        return _r(out, 3)

    def model_detail(self, name: str):
        r = next((r for r in results.runs(self.s, self.w) if r.name == name), None)
        if not r:
            raise ValueError(f"No model named '{name}'.")
        v = results.run_view(self.s, self.w, r, True)
        for st in v.get("stages", []):
            for k in ("beta", "series", "lambda_path", "beta_draws_q"):
                st.pop(k, None)
        if "summary" in v:
            v["summary"].pop("series", None)
        return _r(v, 4)

    def get_results(self):
        r = results.final_or_best(self.s, self.w)
        st, _ = W.stages_of(self.s, r)
        o = self.w.config["outputs"]
        e = W.econ(self.w)
        sm = O.summary(st, e, o["start"], o["end"])
        cv = O.curves(st, e, o["adjustments"], o["start"], o["end"], np.array([0, 0.5, 0.8, 1, 1.2, 1.5, 2.0]))
        ser = sm.pop("series")
        n = len(ser["period"]) // 2
        half = {k: [sum(v[:n]), sum(v[n:])] for k, v in ser["components"].items()}
        bench = benchmarks.view(self.s, [x["channel"] for x in sm["rows"] if x["kind"] == "channel"], self.w.config["model"]["benchmark"])["rows"]
        return _r({"model": r.name, **sm, "contribution_first_and_second_half": half, "response_curves": cv, "benchmarks": bench,
                   "score": results.run_view(self.s, self.w, r)["score"], "questions": self.w.config["setup"]["kbqs"]}, 4)

    def budget_scenario(self, plan: dict | None = None, optimise_total: float | None = None, limits: dict | None = None):
        r = results.final_or_best(self.s, self.w)
        st, _ = W.stages_of(self.s, r)
        o, e = self.w.config["outputs"], W.econ(self.w)
        cv = O.curves(st, e, o["adjustments"], o["start"], o["end"])
        return _r(O.optimise(cv, optimise_total, limits or {}, e) if optimise_total else O.scenario(cv, plan or {}, e), 5)

    def deep_dive(self, level: str, by: str, test_response: bool):
        r = results.final_or_best(self.s, self.w)
        st, ps = W.stages_of(self.s, r)
        p, res = next(((p, x) for p, x in st if p.level == level), (None, None))
        if res is None:
            raise ValueError(f"The final model has no {level} part.")
        o = self.w.config["outputs"]
        out = O.cut(p, res, by, W.econ(self.w), o["start"], o["end"])
        if test_response:
            oc = W.outcome_for(ps, res["spec"], r.results)
            out["separate_models"] = O.segment_test(p, res["spec"], by, oc)
        return _r(out, 3)

    # ---- writing
    def propose_changes(self, summary: str, changes: list):
        trial_items, errs = [], []
        for c in changes:
            it = {"id": uid(), "path": c["path"].strip("/"), "label": c["label"], "to": c.get("to"), "reason": c["reason"], "evidence": c.get("evidence", ""), "status": "open"}
            try:
                it["from"] = current_value(self.s, self.w, it["path"])
                it["to"] = _decoded(it["to"], it["from"])
                check_item(self.s, self.w, it)
                trial_items.append(it)
            except (ValueError, KeyError, TypeError) as e:
                errs.append(f"{it['path']}: {e}")
        if errs:
            raise ValueError("Nothing was recorded. Fix these and send the whole list again. " + " | ".join(errs))
        self.items += [i for i in trial_items if i["from"] != i["to"]]
        self.summary = summary
        return f"Recorded {len(trial_items)} recommendations. The person will accept, edit or reject each one. Now finish with a short message."

    def specs(self, names):
        lev = {"type": "string", "enum": ["hcp", "dma"]}
        tr = _obj({"alpha": {**N_, "description": "Decay per period, 0 to below 1"}, "window": {"type": "integer", "description": "Periods of carry-over kept"}, "delay": {"type": "integer"},
                   "saturation": {"type": "string", "enum": list(tf.SATURATIONS)}, "params": {"type": "object", "description": "power: p. log, negex: k. hill: c, s. none: {}"}, "scale": {"type": "string", "enum": ["typical", "raw"]}},
                  ["alpha", "window", "saturation", "params"])
        d = {
            "get_context": ("Everything the person has entered or approved: business context, questions, expected channel profile, data options, feature choices, status. Call this first.", _obj({})),
            "list_files": ("Uploaded files with current tags, cleaning rules, column facts and detected problems. Row-level data is never returned.", _obj({})),
            "preview_file": ("Most common values of one column, for deciding tags and filters.", _obj({"file": S_, "column": S_})),
            "dataset_summary": ("The joined datasets: variables, control totals against source files, periods, attributes, national totals by period and how much each channel varies.", _obj({})),
            "data_checks": ("Level advice, outliers and correlations for the chosen channels.", _obj({})),
            "test_transform": ("Compare up to 20 adstock and saturation settings for one channel, holding the rest of the model fixed.", _obj({"level": lev, "channel": S_, "transforms": {"type": "array", "items": tr}})),
            "recommend_transforms": ("Grid search over decay, window and saturation for every channel at a level. Says when the data cannot tell settings apart. Takes up to a minute.", _obj({"level": lev})),
            "list_models": ("Leaderboard of fitted models with scores, checks, impact and diagnostics.", _obj({})),
            "model_detail": ("One model in full: specification, coefficients, priors, diagnostics, checks and impact table.", _obj({"name": S_})),
            "fit_models": ("Fit up to 8 new models from the approved feature choices. Fitted models join the leaderboard; nothing is overwritten.", _obj({"models": {"type": "array", "items": _obj({
                "name": {**S_, "description": "Short unique name in plain words"}, "why": {**S_, "description": "What this model tests that the others do not"}, "family": {"type": "string", "enum": list(M.FAMILIES)},
                "entity_effect": {"type": "string", "enum": list(M.ENTITY_EFFECTS)}, "holdout": {"type": "integer"}, "group_by": {**S_, "description": "Segment column, for bayes_hier only"},
                "controls": {"type": "object", "description": "Any of: carryover (bool), trend (none, linear, quadratic), seasonality (none, annual, annual2, quarter_end, month, period), events (list)"},
                "params": {"type": "object", "description": "ridge: lambda. enet: lambda, l1_ratio. bayes: draws, tune, chains, pool_sd"},
                "priors": {"type": "object", "description": "By channel: {impact_pct, rel_sd, source}. Only from stated expectations or benchmarks, and say so in source"},
                "drop_channels": {"type": "array", "items": S_}, "transforms": {"type": "object", "description": "By channel, replaces the chosen setting for this model only"},
                "levels": {"type": "array", "items": lev}, "residual": {**B_, "description": "True (default): the market model explains what the HCP model leaves. False: it stands alone"}}, ["name", "why", "family"])}})),
            "get_results": ("Final model results: impact, ROI, marginal ROI, response curves, benchmarks and score.", _obj({})),
            "budget_scenario": ("Predicted result of a spend plan by channel, or the best split of a total budget inside limits (min and max as multiples of current spend).",
                                _obj({"plan": {"type": "object"}, "optimise_total": N_, "limits": {"type": "object", "description": "{channel: {min: 0.7, max: 1.3}}"}}, [])),
            "deep_dive": ("Results by an attribute such as segment or region. test_response also fits a separate model per group.", _obj({"level": lev, "by": S_, "test_response": B_})),
            "propose_changes": ("Record recommended changes to the workflow for the person to accept, edit or reject. This is the only way to change anything. "
                                "Paths use '/', and list items are addressed by name, for example setup/kbqs, setup/profile, files/<file name>/columns/<column>/role, files/<file name>/kind, files/<file name>/filters, "
                                "review/variables/<variable>/use, features/target, features/stages/hcp/channels/<channel>/transform, features/stages/dma/channels/<channel>/use, features/stages/hcp/controls/seasonality, "
                                "features/treatments/<variable>, features/custom_events/<name>, outputs/commentary, final_run (value is a model name).",
                                _obj({"summary": {**S_, "description": "Two or three sentences for the person"}, "changes": {"type": "array", "items": _obj({
                                    "path": S_, "label": {**S_, "description": "The change in plain words, under 12 words"}, "to": {"description": "New value, in the same shape as the current one"},
                                    "reason": {**S_, "description": "Why, in one or two sentences"}, "evidence": {**S_, "description": "The numbers behind it, copied from a tool result"}})}})),
        }
        return [{"spec": {"name": n, "description": d[n][0], "input_schema": d[n][1]}, "fn": getattr(self, n)} for n in names]


def _decoded(v, now):
    """Some models send an object or number as text. Read it back when the current value shows that is what was meant."""
    if isinstance(v, str) and not isinstance(now, str):
        try:
            x = json.loads(v)
        except ValueError:
            return v
        if isinstance(x, (dict, list)) or now is not None and not isinstance(x, str):
            return x
    return v


def current_value(s, w, path):
    head, _, rest = path.partition("/")
    try:
        if head == "files":
            n, _, sub = rest.partition("/")
            f = next(f for f in W.files(s, w) if f.name == n)
            return W.get_path(f.config, sub)
        if head == "final_run":
            r = s.get(Run, w.final_run_id) if w.final_run_id else None
            return r.name if r else None
        return W.get_path(w.config[head], rest)
    except (ValueError, KeyError, StopIteration):
        return None


def check_item(s, w, it):
    """Try the change on a copy, so a proposal that cannot work is never shown."""
    from ..data import ingest
    head, _, rest = it["path"].partition("/")
    if head == "files":
        n, _, sub = rest.partition("/")
        f = next((f for f in W.files(s, w) if f.name == n), None)
        if not f:
            raise ValueError("no such file")
        c = copy.deepcopy(f.config); W.set_path(c, sub, it["to"]); ingest.validate_config(W.read_blob(f.blob), c)
    elif head == "final_run":
        if it["to"] not in [r.name for r in results.runs(s, w) if r.status == "done"]:
            raise ValueError("no finished model with that name")
    elif head in w.config and head != "deepdive":
        c = copy.deepcopy(w.config[head]); W.set_path(c, rest, it["to"]); W.validate(w, head, c)
    else:
        raise ValueError("not a setting")


def fit_from_request(s, w, m: dict, source: str, author: str) -> Run:
    lv = m.get("levels") or None
    rec = W.recipe(w, m["family"], m.get("params"), m.get("entity_effect") or "fixed", m.get("residual", True), int(m.get("holdout", 3)), lv)
    prior = {p["channel"]: p for p in results.context(w)["profile"]}
    names = {c["name"] for sp in rec["stages"] for c in sp["channels"]}
    unknown = (set(m.get("drop_channels") or []) | set(m.get("transforms") or {}) | set(m.get("priors") or {})) - names
    if unknown:
        raise ValueError(f"Not in the chosen channels: {', '.join(sorted(unknown))}.")
    for sp in rec["stages"]:
        sp["channels"] = [{**c, "transform": {**c["transform"], **((m.get("transforms") or {}).get(c["name"]) or {})}} for c in sp["channels"] if c["name"] not in (m.get("drop_channels") or [])]
        ev = (m.get("controls") or {}).get("events")
        sp["controls"] = {**sp["controls"], **(m.get("controls") or {})}
        if ev is None:
            sp["controls"]["events"] = sp["controls"].get("events") or []
        if m["family"] == "bayes_hier":
            attrs = w.config["features"]["stages"][sp["level"]].get("attributes") or []
            if m.get("group_by") in attrs:
                sp["group_by"] = m["group_by"]
            else:
                sp["family"] = "bayes"
        if sp["family"].startswith("bayes"):
            sp["priors"] = {**results.priors_from_profile(sp, prior), **{k: v for k, v in (m.get("priors") or {}).items() if k in {c["name"] for c in sp["channels"]}}}
    rec["stages"] = [sp for sp in rec["stages"] if sp["channels"]]
    if m["family"] == "bayes_hier" and not any(sp["family"] == "bayes_hier" for sp in rec["stages"]):
        raise ValueError(f"No level has the segment '{m.get('group_by')}'.")
    return save_run(s, w, m["name"], rec, source, author, m.get("why", ""))


def save_run(s, w, name, rec, source, author, why="", progress=None) -> Run:
    have = {r.name for r in results.runs(s, w, True)}
    base, k = name.strip()[:180] or "Model", 2
    name = base
    while name in have:
        name = f"{base} ({k})"; k += 1
    res = W.fit_recipe(s, w.build_id, rec, progress)
    r = Run(workflow_id=w.id, build_id=w.build_id, name=name, source=source, author=author, why=why or "", recipe=rec, results=res, status="done", metrics={x["spec"]["level"]: x["metrics"] for x in res})
    s.add(r); s.flush()
    return r
