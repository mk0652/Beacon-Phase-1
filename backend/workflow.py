"""Workflow state: configuration per stage, status, change log, datasets and model recipes."""
from __future__ import annotations

import copy
import io
import threading
from collections import OrderedDict

import numpy as np
import pandas as pd
from sqlalchemy import select

from .data import ard, ingest
from .db import Build, File, Log, Run, Workflow
from .engine import features as F
from .engine import model as M
from .engine import transforms as tf
from .engine.panel import Panel, from_frame

STAGES = ["setup", "data", "review", "features", "model", "outputs", "deepdive"]
LABELS = {"setup": "Setup", "data": "Data files", "review": "Data review", "features": "Features", "model": "Models", "outputs": "Results", "deepdive": "Deep-dives"}
REQUIRED = {"brand_name": "Brand", "market": "Market", "objective": "Objective"}
# Setup fields that only change how results are valued: they recompute at once and make nothing out of date
LIVE_SETUP = {"value_per_unit", "long_term_factor", "currency", "profile", "promo_low", "promo_high", "spend"}


def blank_config() -> dict:
    return {
        "setup": {"brand_name": "", "market": "", "therapy_area": "", "indication": "", "audience": "", "objective": "", "decisions": "", "scope": "", "market_context": "",
                  "kbqs": [], "profile": [], "promo_low": None, "promo_high": None, "value_per_unit": None, "long_term_factor": None, "currency": "USD"},
        "review": {"variables": [], "freq": "month", "missing_sales": "zero", "universe": "sales", "start": None, "end": None},
        "features": {"target": None, "stages": {}, "custom_events": [], "treatments": [], "merged": [], "grid": {}},
        "model": {"weights": {"statistical": 40, "business": 30, "benchmark": 30}, "benchmark": {"map": {}, "filters": {}}},
        "outputs": {"start": None, "end": None, "spend": {}, "adjustments": {}, "commentary": None},
        "deepdive": {},
    }


# ---------------------------------------------------------------- diff, log, status
def _named(x):
    for k in ("name", "channel", "id", "variable", "text"):
        if isinstance(x, dict) and x.get(k):
            return str(x[k])
    return None


def diff(a, b, path="") -> list[dict]:
    if a == b:
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in dict.fromkeys([*a, *b]) for d in diff(a.get(k), b.get(k), f"{path}.{k}" if path else str(k))]
    if isinstance(a, list) and isinstance(b, list) and all(_named(x) for x in a + b) and len({_named(x) for x in a}) == len(a) and len({_named(x) for x in b}) == len(b):
        A, B = {_named(x): x for x in a}, {_named(x): x for x in b}
        return [d for k in dict.fromkeys([*A, *B]) for d in diff(A.get(k), B.get(k), f"{path}.{k}" if path else k)]
    return [{"path": path, "from": a, "to": b}]


def record(s, w: Workflow, actor: str, stage: str, action: str, changes=None, reason="", by_agent=False):
    s.add(Log(workflow_id=w.id, actor=actor, stage=stage, action=action[:300], changes=(changes or [])[:200], reason=reason or "", by_agent=by_agent))


def touch(w: Workflow, stage: str, why: str, downstream=True):
    """The stage changed: it is a draft again and later work is flagged, never deleted."""
    st = copy.deepcopy(w.status or {})
    st[stage] = {"state": "draft"}
    if downstream:
        for later in STAGES[STAGES.index(stage) + 1:]:
            if st.get(later, {}).get("state") in ("approved", "draft"):
                st[later] = {"state": "stale", "why": why, "was": st[later]["state"]}
    w.status = st


def update_stage(s, w: Workflow, stage: str, new: dict, actor: str, reason="", by_agent=False) -> list[dict]:
    if stage not in blank_config():
        raise ValueError("Unknown stage.")
    old = w.config.get(stage, {})
    new = {**old, **new}
    unknown = set(new) - set(blank_config()[stage]) - set(old)
    if unknown:
        raise ValueError(f"Unknown setting: {', '.join(sorted(unknown))}.")
    validate(w, stage, new)
    ch = diff(old, new)
    if not ch:
        return []
    w.config = {**w.config, stage: new}
    roots = {c["path"].split(".")[0] for c in ch}
    silent = (stage == "setup" and roots <= LIVE_SETUP) or stage in ("outputs", "deepdive") or stage == "model"
    touch(w, stage, f"{LABELS[stage]} changed", downstream=not silent)
    record(s, w, actor, stage, f"Changed {LABELS[stage].lower()}", ch, reason, by_agent)
    return ch


def _num(v, name, lo=None, hi=None):
    if v in (None, ""):
        return
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.")
    if not np.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError(f"{name} must be between {lo} and {hi}." if hi is not None else f"{name} must be at least {lo}.")


def validate(w: Workflow, stage: str, c: dict):
    if stage == "setup":
        for k in ("value_per_unit", "long_term_factor"):
            _num(c.get(k), k.replace("_", " ").capitalize(), 0)
        for k in ("promo_low", "promo_high"):
            _num(c.get(k), "Expected promotion share", 0, 100)
        for p in c["profile"]:
            if not p.get("channel"):
                raise ValueError("Every row of the channel profile needs a channel.")
            _num(p.get("impact_low"), f"Expected impact for {p['channel']}", 0, 100); _num(p.get("impact_high"), f"Expected impact for {p['channel']}", 0, 100)
    if stage == "features":
        if len({t.get("name") for t in c["custom_events"]}) != len(c["custom_events"]):
            raise ValueError("Two events share a name.")
        for lev, st in c["stages"].items():
            if lev not in ("hcp", "dma"):
                raise ValueError(f"Unknown level '{lev}'.")
            for ch in st.get("channels", []):
                ch["transform"] = tf.clean_transform(ch.get("transform"))
    if stage == "model":
        for k, v in c["weights"].items():
            _num(v, f"{k.capitalize()} weight", 0, 100)
        if sum(float(v or 0) for v in c["weights"].values()) <= 0:
            raise ValueError("At least one score weight must be above 0.")


# ---------------------------------------------------------------- files and datasets
def to_parquet(df: pd.DataFrame) -> bytes:
    d = df.copy()
    for c in d.columns:
        if d[c].dtype == object:
            d[c] = d[c].map(lambda v: None if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v))
    b = io.BytesIO(); d.to_parquet(b, index=False); return b.getvalue()


def read_blob(b: bytes, columns=None) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(b), columns=columns)


def _needed(f, variables) -> list[str] | None:
    """The columns the join can use, so the others are not held in memory. None means all of them."""
    c = f.config
    if c.get("dedupe") == "__row__":                # compares whole rows
        return None
    use = {k for k, v in c["columns"].items() if v.get("role") not in (None, "ignore")} | {c.get("dedupe"), c.get("split_by"), c.get("share_spend")}
    use |= {x["column"] for k in ("filters", "fixes") for x in c.get(k, [])} | {p for x in c.get("fixes", []) for p in x.get("parts", [])}
    for v in variables:
        if v["file_id"] == f.id:
            use |= {v.get("column"), v.get("split_by"), v.get("spend_column"), *(v.get("columns") or [])}
    return [k for k in c["columns"] if k in use] or None


def files(s, w) -> list[File]:
    return list(s.scalars(select(File).where(File.workflow_id == w.id).order_by(File.name)))


def add_file(s, w, filename: str, content: bytes, actor: str) -> list[File]:
    out = []
    have = {f.name for f in files(s, w)}
    for name, df in ingest.read_tables(filename, content):
        base, k = name, 2
        while name in have:
            name = f"{base} ({k})"; k += 1
        have.add(name)
        cfg = ingest.suggest(base, df)
        prof = ingest.profile(df, cfg)
        prof["suggested_config"] = copy.deepcopy(cfg)
        f = File(workflow_id=w.id, name=name, source_name=filename, rows=len(df), config=cfg, profile=prof, blob=to_parquet(df))
        s.add(f); out.append(f)
    touch(w, "data", "Data files changed")
    record(s, w, actor, "data", f"Added {', '.join(f.name for f in out)}")
    return out


def set_file_config(s, w, f: File, cfg: dict, actor: str, reason="", by_agent=False):
    df = read_blob(f.blob)
    cfg = {**f.config, **{k: v for k, v in cfg.items() if k in f.config}}
    cfg = ingest.validate_config(df, copy.deepcopy(cfg))
    ch = [{**c, "path": f"{f.name}.{c['path']}"} for c in diff(f.config, cfg)]
    if ch:
        f.config = cfg
        prof = ingest.profile(df, cfg)
        prof["suggested_config"] = copy.deepcopy(f.profile.get("suggested_config", f.config))
        f.profile = prof
        touch(w, "data", "Data files changed")
        record(s, w, actor, "data", f"Changed how {f.name} is read", ch, reason, by_agent)


def catalogue(s, w) -> list[dict]:
    """Variables on offer now, keeping the choices already made for ones that still exist."""
    fl = files(s, w)
    need = {"sales", "combined"} | ({"event_details", "hcp_activity"} if any(f.config["kind"] == "event_details" for f in fl) else set())
    new = ard.variable_catalogue([{"id": f.id, "name": f.name, "config": f.config, **({"df": read_blob(f.blob)} if f.config["kind"] in need else {})} for f in fl])
    old = {(v["file_id"], v["column"]): v for v in w.config["review"]["variables"]}
    for v in new:
        o = old.get((v["file_id"], v["column"]))
        if o:
            v.update({k: o[k] for k in ("name", "use", "agg", "split_by") if k in o}, why=o.get("why", v["why"]))
    return new


def build_datasets(s, w, actor, progress=None, reason="") -> Build:
    say = progress or (lambda *_: None)
    cfg = w.config["review"]
    if not cfg["variables"]:
        cfg = {**cfg, "variables": catalogue(s, w)}
        w.config = {**w.config, "review": cfg}
    say(0.1, "Reading files")
    with _lock:
        _cache.clear()                              # room for the join; read again when next needed
    fs = [{"id": f.id, "name": f.name, "config": f.config, "df": read_blob(f.blob, _needed(f, cfg["variables"]))} for f in files(s, w)]
    say(0.4, "Joining")
    r = ard.build(fs, cfg["variables"], cfg, release=True)
    info = {"reconciliation": r["reconciliation"], "steps": r["steps"], "notes": r["notes"], "meta": {k: r[k][1] for k in ("hcp", "dma") if r[k]}}
    say(0.8, "Saving")
    b = Build(workflow_id=w.id, info=info, **{k: to_parquet(r[k][0]) for k in ("hcp", "dma") if r[k]})
    s.add(b); s.flush()
    w.build_id = b.id
    touch(w, "review", "Datasets were rebuilt")
    bad = sum(x["status"] == "fail" for x in info["reconciliation"])
    record(s, w, actor, "review", f"Built datasets. {len(info['reconciliation']) - bad} of {len(info['reconciliation'])} totals tie to the source files.", reason=reason)
    if not w.config["features"]["stages"]:
        w.config = {**w.config, "features": default_features(info["meta"])}
    else:
        w.config = {**w.config, "features": refit_features(w.config["features"], info["meta"])}
    return b


_cache: OrderedDict = OrderedDict()
_lock = threading.Lock()


def panels(s, build_id: str | None) -> dict[str, Panel]:
    if not build_id:
        raise ValueError("Build the datasets in Data review first.")
    with _lock:
        if build_id in _cache:
            _cache.move_to_end(build_id); return _cache[build_id]
    b = s.get(Build, build_id)
    if not b:
        raise ValueError("The datasets for this step are missing. Build them again in Data review.")
    out = {k: from_frame(read_blob(getattr(b, k)), b.info["meta"][k]) for k in ("hcp", "dma") if getattr(b, k)}
    with _lock:
        _cache[build_id] = out
        while len(_cache) > 4:
            _cache.popitem(last=False)
    return out


# ---------------------------------------------------------------- features and recipes
def _per(meta, name):
    if name in meta["rates"]:
        return None
    if meta["level"] != "dma":
        return None
    return next((a for a in meta["attributes"] if "pop" in a.split("_")[0]), None) or next((a for a in ("hcp_count", "modelled_hcps") if a in meta["attributes"]), None)


def default_stage(meta, channels) -> dict:
    ev = [e for e in meta["events"]]
    # Under two full years, season cannot be told from trend. Period effects remove both by comparing entities within a period.
    long_ = (pd.Timestamp(meta["periods"][-1]) - pd.Timestamp(meta["periods"][0])).days >= 690
    short = "period" if meta["entities"] >= 30 else "none"
    size = next((a for a in meta["attributes"] if a == "hcp_count"), None) or ("modelled_hcps" if "modelled_hcps" in meta["attributes"] else None)
    return {"enabled": True, "attributes": [a for a in meta["attributes"] if a not in ("dma", "dma_name", "population", "hcp_count", "modelled_hcps")], "size": size if meta["level"] == "dma" else None,
            "channels": [{"name": n, "use": True, "per": _per(meta, n), "transform": dict(tf.DEFAULT_TRANSFORM), "source": "default"} for n in channels],
            "controls": {"carryover": False, "trend": "quadratic" if long_ else "linear", "seasonality": ("month" if meta["freq"] == "month" else "annual2") if long_ else short, "events": ev},
            "interactions": [], "window": {"start": None, "end": None}}


def default_features(metas) -> dict:
    f = blank_config()["features"]
    st = {}
    if "hcp" in metas and metas["hcp"]["channels"]:
        st["hcp"] = default_stage(metas["hcp"], metas["hcp"]["channels"])
    if "dma" in metas:
        nat = [n for n in metas["dma"]["channels"] if n in metas["dma"]["native"]] if "hcp" in st else metas["dma"]["channels"]
        if nat:
            st["dma"] = default_stage(metas["dma"], nat)
    f["stages"] = st
    sales = next(iter(metas.values()))["sales"]
    f["target"] = next((x for x in ("trx", "nts", "units", "nrx", "nbrx") if x in sales), sales[0])
    return f


def refit_features(f, metas) -> dict:
    """After a rebuild keep every choice whose variable still exists and add new channels switched off."""
    f = copy.deepcopy(f); d = default_features(metas)
    sales = {x for m in metas.values() for x in m["sales"]}
    if f["target"] not in sales:
        f["target"] = d["target"]
    merged = {m["name"] for m in f.get("merged") or []}
    for lev in list(f["stages"]):
        if lev not in metas:
            del f["stages"][lev]; continue
        st, m = f["stages"][lev], metas[lev]
        st["channels"] = [c for c in st["channels"] if c["name"] in m["channels"] or c["name"] in merged]
        have = {c["name"] for c in st["channels"]}
        st["channels"] += [{**c, "use": False} for c in d["stages"].get(lev, {"channels": []})["channels"] if c["name"] not in have]
        custom = {e["name"] for e in f.get("custom_events") or []}
        st["controls"]["events"] = [e for e in st["controls"]["events"] if e in m["events"] or e in custom]
    for lev in d["stages"]:
        f["stages"].setdefault(lev, d["stages"][lev])
    return f


def recipe(w, family="ols", params=None, entity_effect="fixed", residual=True, holdout=3, levels=None, name=None) -> dict:
    """Model recipe from the current feature choices."""
    f = w.config["features"]
    out = []
    for lev in ("hcp", "dma"):
        st = f["stages"].get(lev)
        if not st or not st["enabled"] or (levels and lev not in levels):
            continue
        ch = [{"name": c["name"], "per": c.get("per"), "transform": c["transform"]} for c in st["channels"] if c["use"]]
        if not ch:
            continue
        keep = {c["name"] for c in ch}
        out.append(M.default_spec(lev, f["target"], ch, size=st.get("size"), controls=copy.deepcopy(st["controls"]), window=st.get("window") or {},
                                  interactions=[i for i in st.get("interactions") or [] if set(i) <= keep], family=family, params=dict(params or {}),
                                  entity_effect=entity_effect, holdout=holdout, residual_of="hcp" if lev == "dma" and residual and out else None))
    if not out:
        raise ValueError("Choose at least one channel in Features.")
    return {"stages": out, "features": {k: copy.deepcopy(f[k]) for k in ("custom_events", "treatments", "merged")}}


def prepared(s, build_id, features) -> dict[str, Panel]:
    return {k: F.prepare(p, _for_level(p, features)) for k, p in panels(s, build_id).items()}


def _for_level(p, f):
    return {**f, "merged": [m for m in f.get("merged") or [] if all(q in p.values for q in m["parts"])]}


def first_stage(ps, res_hcp) -> np.ndarray:
    """HCP-channel sales added up to each market, to subtract before the market model."""
    h, d = ps["hcp"], ps["dma"]
    con = M.channel_contribution(h, res_hcp).sum(2)
    idx = {e: i for i, e in enumerate(d.entities)}
    pos = np.array([idx.get(x, -1) for x in h.attrs["dma"].astype(str)])
    out = np.zeros(d.shape)
    ok = pos >= 0
    np.add.at(out, pos[ok], con[ok])
    return out


def outcome_for(ps, spec, results) -> np.ndarray | None:
    if spec.get("residual_of") != "hcp":
        return None
    r = next((r for r in results if r["spec"]["level"] == "hcp"), None)
    if r is None:
        raise ValueError("The market model is set to use what the HCP model leaves unexplained, but this recipe has no HCP model.")
    return ps["dma"].values[spec["target"]] - first_stage(ps, r)


def fit_recipe(s, build_id, rec, progress=None) -> list[dict]:
    ps = prepared(s, build_id, rec.get("features") or {})
    say = progress or (lambda *_: None)
    out, n = [], len(rec["stages"])
    for i, spec in enumerate(sorted(rec["stages"], key=lambda x: x["level"] != "hcp")):
        if spec["level"] not in ps:
            raise ValueError(f"There is no {spec['level'].upper()} dataset.")
        lab = {"hcp": "HCP model", "dma": "Market model"}[spec["level"]]
        out.append(M.fit(ps[spec["level"]], spec, outcome_for(ps, spec, out), lambda f, m, i=i, lab=lab: say((i + f) / n, f"{lab}: {m.lower()}")))
    return out


def stages_of(s, run: Run):
    ps = prepared(s, run.build_id, run.recipe.get("features") or {})
    return [(ps[r["spec"]["level"]], r) for r in run.results], ps


def econ(w) -> dict:
    c = w.config["setup"]
    return {"value_per_unit": c.get("value_per_unit"), "long_term_factor": c.get("long_term_factor"), "spend": {k: v for k, v in w.config["outputs"]["spend"].items() if v not in (None, "")}}


# ---------------------------------------------------------------- change by path (agents and proposals)
def _step(cur, key):
    if isinstance(cur, dict):
        if key not in cur:
            raise ValueError(f"'{key}' does not exist here. Available: {', '.join(map(str, list(cur)[:30]))}.")
        return cur[key]
    if isinstance(cur, list):
        for x in cur:
            if _named(x) == key:
                return x
        raise ValueError(f"No item named '{key}'. Available: {', '.join(str(_named(x)) for x in cur[:30])}.")
    raise ValueError(f"Cannot look for '{key}' inside a single value.")


def get_path(cfg, path: str):
    cur = cfg
    for k in path.split("/"):
        cur = _step(cur, k)
    return cur


def set_path(cfg, path: str, value):
    """Paths use '/', and list items are addressed by name: features/stages/hcp/channels/calls/transform."""
    parts = path.split("/")
    cur = cfg
    for k in parts[:-1]:
        cur = _step(cur, k)
    last = parts[-1]
    if isinstance(cur, dict):
        if last not in cur and not (len(parts) >= 2 and parts[-2] in ("spend", "adjustments", "map", "filters", "grid", "params")):
            raise ValueError(f"'{last}' does not exist here. Available: {', '.join(map(str, list(cur)[:30]))}.")
        cur[last] = value
    elif isinstance(cur, list):
        i = next((i for i, x in enumerate(cur) if _named(x) == last), None)
        if value is None and i is not None:
            cur.pop(i)
        elif i is None:
            if not isinstance(value, dict):
                raise ValueError(f"No item named '{last}'.")
            cur.append(value)
        else:
            cur[i] = {**cur[i], **value} if isinstance(value, dict) else value
    else:
        raise ValueError(f"'{path}' is not a setting.")


def apply_items(s, w, stage, items, actor, by_agent, reason="") -> None:
    """Apply accepted changes to the config or to the file settings."""
    cfg = copy.deepcopy(w.config)
    fs = {f.name: f for f in files(s, w)}
    fcfg: dict[str, dict] = {}
    touched = set()
    for it in items:
        head, _, rest = it["path"].partition("/")
        if head == "files":
            name, _, sub = rest.partition("/")
            if name not in fs or not sub:
                raise ValueError(f"No file named '{name}'.")
            set_path(fcfg.setdefault(name, copy.deepcopy(fs[name].config)), sub, it["to"])
        elif head == "final_run":
            r = s.scalar(select(Run).where(Run.workflow_id == w.id, Run.name == it["to"], Run.status == "done", Run.archived.is_(False)).order_by(Run.created_at.desc()))
            if not r:
                raise ValueError(f"No finished model named '{it['to']}'.")
            choose_final(s, w, r, actor, reason or it.get("reason", ""), by_agent)
        elif head in cfg:
            if not rest:
                raise ValueError("Give the full path of the setting to change.")
            set_path(cfg[head], rest, it["to"]); touched.add(head)
        else:
            raise ValueError(f"Unknown setting '{it['path']}'.")
    for n, c in fcfg.items():
        set_file_config(s, w, fs[n], c, actor, reason, by_agent)
    for st in touched:
        update_stage(s, w, st, cfg[st], actor, reason, by_agent)


def choose_final(s, w, r: Run, actor, reason, by_agent=False):
    old = s.get(Run, w.final_run_id) if w.final_run_id else None
    w.final_run_id = r.id
    touch(w, "model", "A different model was chosen")
    record(s, w, actor, "model", f"Chose {r.name} as the final model", [{"path": "final model", "from": old.name if old else None, "to": r.name}], reason, by_agent)
