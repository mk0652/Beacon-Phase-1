"""Beacon API."""
from __future__ import annotations

import copy
import logging
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import func, select
from sqlalchemy.orm.exc import StaleDataError

from . import auth, benchmarks, export, jobs, results, settings, connectors
from . import workflow as W
from .agents import core, definitions, rules
from .agents.providers import factory
from .agents.tools import Tools, check_item, fit_from_request, save_run
from .data import ingest
from .db import Benchmark, Brand, Build, DataConnection, File, Job, Log, Member, Message, Proposal, Run, Session, User, Version, Workflow, init
from .engine import features as F
from .engine import model as M
from .engine import outputs as O
from .engine import transforms as tf

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def life(_):
    init(); jobs.recover()
    yield

app = FastAPI(title="Beacon", lifespan=life, docs_url=None if settings.PRODUCTION else "/api/docs", redoc_url=None, openapi_url=None if settings.PRODUCTION else "/api/openapi.json")
app.add_middleware(GZipMiddleware, minimum_size=2000)
app.include_router(connectors.router)
API = "/api"
Wf, Usr, Db = Depends(auth.workflow), Depends(auth.user), Depends(auth.db)


@app.exception_handler(ValueError)
async def _value(_, e):
    return JSONResponse({"detail": str(e)}, 422)


@app.exception_handler(StaleDataError)
async def _stale(_, e):
    return JSONResponse({"detail": "Someone else changed this workflow a moment ago. Reload to see their change, then try again."}, 409)


@app.middleware("http")
async def headers(req: Request, nxt):
    if int(req.headers.get("content-length") or 0) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        return JSONResponse({"detail": f"Files can be up to {settings.MAX_UPLOAD_MB} MB per upload."}, 413)
    r = await nxt(req)
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["X-Frame-Options"] = "DENY"
    r.headers["Referrer-Policy"] = "same-origin"
    r.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; font-src 'self' data:; frame-ancestors 'none'"
    if req.url.path.startswith(API):
        r.headers["Cache-Control"] = "no-store"
    return r


def clean(x):
    """JSON cannot carry NaN or infinity."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def out(x):
    return JSONResponse(clean(jsonable_encoder(x, custom_encoder={np.generic: lambda v: v.item()})))


def iso(d):
    return d.isoformat() + "Z"


# ================================================================ sign-in and people
class NewUser(BaseModel):
    email: EmailStr
    name: str = Field(min_length=1, max_length=120)
    password: str = Field(max_length=200)
    admin: bool = False
    code: str = ""


def me_view(u):
    return {"id": u.id, "email": u.email, "name": u.name, "admin": u.admin, "active": u.active}


@app.get(API + "/auth/status")
def status(s=Db):
    return {"needs_setup": s.scalar(select(func.count()).select_from(User)) == 0, "needs_code": bool(settings.SETUP_CODE)}


@app.post(API + "/auth/setup")
def setup(b: NewUser, r: Response, s=Db):
    if s.scalar(select(func.count()).select_from(User)):
        raise HTTPException(409, "An administrator already exists. Sign in instead.")
    if settings.SETUP_CODE and b.code != settings.SETUP_CODE:
        raise HTTPException(403, "The setup code is not right.")
    u = User(email=b.email.lower(), name=b.name, password=auth.hash_password(b.password), admin=True)
    s.add(u); s.commit(); auth.set_cookie(r, u)
    return me_view(u)


@app.post(API + "/auth/login")
def do_login(req: Request, r: Response, email: str = Body(), password: str = Body(), s=Db):
    u = auth.login(s, email, password, req.client.host if req.client else "?")
    auth.set_cookie(r, u)
    return me_view(u)


@app.post(API + "/auth/logout")
def logout(r: Response):
    r.delete_cookie(auth.COOKIE)
    return {}


@app.get(API + "/auth/me")
def me(u=Usr):
    return me_view(u)


@app.post(API + "/auth/password")
def password(r: Response, current: str = Body(), new: str = Body(), u=Usr, s=Db):
    if not auth.check_password(current, u.password):
        raise HTTPException(403, "The current password is not right.")
    u.password = auth.hash_password(new); u.token_version += 1; s.commit(); auth.set_cookie(r, u)
    return {}


@app.get(API + "/users")
def users(_=Depends(auth.admin), s=Db):
    mem = {}
    for m in s.scalars(select(Member)):
        mem.setdefault(m.user_id, []).append(m.brand_id)
    return [{**me_view(u), "brands": mem.get(u.id, [])} for u in s.scalars(select(User).order_by(User.name))]


@app.post(API + "/users")
def add_user(b: NewUser, _=Depends(auth.admin), s=Db):
    if s.scalar(select(User).where(User.email == b.email.lower())):
        raise HTTPException(409, "Someone already uses this email.")
    u = User(email=b.email.lower(), name=b.name, password=auth.hash_password(b.password), admin=b.admin)
    s.add(u); s.commit()
    return me_view(u)


@app.put(API + "/users/{uid}")
def edit_user(uid: str, brands: list[str] | None = Body(None), active: bool | None = Body(None), password: str | None = Body(None), admin: bool | None = Body(None), a=Depends(auth.admin), s=Db):
    u = s.get(User, uid)
    if not u:
        raise HTTPException(404, "Not found.")
    if u.id == a.id and (active is False or admin is False):
        raise HTTPException(409, "You cannot remove your own administrator access.")
    if active is not None:
        u.active = active; u.token_version += 1
    if admin is not None:
        u.admin = admin
    if password:
        u.password = auth.hash_password(password); u.token_version += 1
    if brands is not None:
        for m in s.scalars(select(Member).where(Member.user_id == uid)):
            s.delete(m)
        s.flush()
        s.add_all([Member(brand_id=b, user_id=uid) for b in set(brands) if s.get(Brand, b)])
    s.commit()
    return {}


# ================================================================ brands and workflows
def wf_card(w):
    st = w.status or {}
    done = sum(st.get(k, {}).get("state") == "approved" for k in W.STAGES)
    cur = next((k for k in W.STAGES if st.get(k, {}).get("state") != "approved"), "deepdive")
    return {"id": w.id, "name": w.name, "brand_id": w.brand_id, "updated_at": iso(w.updated_at), "created_by": w.created_by, "approved": done, "stages": len(W.STAGES), "current": cur, "archived": w.archived,
            "stale": [k for k in W.STAGES if st.get(k, {}).get("state") == "stale"]}


@app.get(API + "/home")
def home(u=Usr, s=Db):
    ids = auth.brand_ids(s, u)
    br = [b for b in s.scalars(select(Brand).order_by(Brand.name)) if ids is None or b.id in ids]
    ws = [w for w in s.scalars(select(Workflow).order_by(Workflow.updated_at.desc())) if any(b.id == w.brand_id for b in br)]
    return {"brands": [{"id": b.id, "name": b.name} for b in br], "workflows": [wf_card(w) for w in ws], "demo": settings.DEMO_DIR.is_dir() and any(settings.DEMO_DIR.glob("*.csv"))}


@app.post(API + "/brands")
def add_brand(name: str = Body(embed=True), u=Usr, s=Db):
    name = name.strip()[:160]
    if not name:
        raise HTTPException(422, "Give the brand a name.")
    if s.scalar(select(Brand).where(func.lower(Brand.name) == name.lower())):
        raise HTTPException(409, "A brand with this name exists. Ask an administrator for access if you cannot see it.")
    b = Brand(name=name); s.add(b); s.flush()
    if not u.admin:
        s.add(Member(brand_id=b.id, user_id=u.id))
    s.commit()
    return {"id": b.id, "name": b.name}


@app.post(API + "/workflows")
def new_workflow(name: str = Body(), brand_id: str = Body(), copy_of: str | None = Body(None), u=Usr, s=Db):
    b = s.get(Brand, brand_id)
    if not b:
        raise HTTPException(404, "Not found.")
    auth.check_brand(s, u, brand_id)
    cfg = W.blank_config(); cfg["setup"]["brand_name"] = b.name
    w = Workflow(name=name.strip()[:200] or "Untitled", brand_id=brand_id, config=cfg, status={}, created_by=u.name)
    s.add(w); s.flush()
    if copy_of:
        o = s.get(Workflow, copy_of)
        if not o:
            raise HTTPException(404, "Not found.")
        auth.check_brand(s, u, o.brand_id)
        w.config, w.status = copy.deepcopy(o.config), copy.deepcopy(o.status)
        w.config["setup"]["brand_name"] = b.name
        ids = {}
        for f in W.files(s, o):
            n = File(workflow_id=w.id, name=f.name, source_name=f.source_name, rows=f.rows, config=f.config, profile=f.profile, blob=f.blob); s.add(n); s.flush(); ids[f.id] = n.id
        c = copy.deepcopy(w.config)
        for v in c["review"]["variables"]:
            v["file_id"] = ids.get(v["file_id"], v["file_id"])
        w.config = c
        if o.build_id and (ob := s.get(Build, o.build_id)):
            nb = Build(workflow_id=w.id, info=ob.info, hcp=ob.hcp, dma=ob.dma); s.add(nb); s.flush(); w.build_id = nb.id
            for r in results.runs(s, o):
                if r.status == "done" and r.build_id == o.build_id:
                    nr = Run(workflow_id=w.id, build_id=nb.id, name=r.name, source=r.source, author=r.author, why=r.why, recipe=r.recipe, results=r.results, metrics=r.metrics, status="done", overrides=r.overrides)
                    s.add(nr); s.flush()
                    if r.id == o.final_run_id:
                        w.final_run_id = nr.id
        W.record(s, w, u.name, "setup", f"Copied from {o.name}")
    else:
        W.touch(w, "setup", "", False)
        W.record(s, w, u.name, "setup", "Created the workflow")
    s.commit()
    return wf_card(w)


def job_view(j):
    f, msg = jobs.live.get(j.id, (j.progress, j.message))
    return {"id": j.id, "kind": j.kind, "status": "running" if j.status == "queued" and j.id in jobs.live else j.status, "progress": f, "message": msg, "error": j.error, "result": j.result, "author": j.author}


@app.get(API + "/workflows/{wid}")
def get_workflow(w=Wf, s=Db):
    props = s.scalars(select(Proposal).where(Proposal.workflow_id == w.id, Proposal.open).order_by(Proposal.created_at.desc()))
    active = s.scalars(select(Job).where(Job.workflow_id == w.id, Job.status.in_(["queued", "running"])))
    # Older uploads auto-selected exact-row deduplication. Require a fresh explicit decision.
    migrated = False
    for f in W.files(s, w):
        if f.config.get("dedupe") and not f.config.get("dedupe_approved", False):
            f.config = {**f.config, "dedupe": None, "dedupe_approved": False}
            prof = ingest.profile(W.read_blob(f.blob), f.config)
            prof["suggested_config"] = copy.deepcopy(f.profile.get("suggested_config", f.config))
            f.profile = prof
            migrated = True
    if migrated:
        s.commit()
    bd = results.build_info(s, w)
    return out({**wf_card(w), "rev": w.rev, "brand": s.get(Brand, w.brand_id).name, "config": w.config, "status": w.status, "final_run_id": w.final_run_id,
                "files": [{"id": f.id, "name": f.name, "source_name": f.source_name, "rows": f.rows, "config": f.config, "profile": f.profile, "created_at": iso(f.created_at)} for f in W.files(s, w)],
                "build": bd and {**bd, "meta": {k: {a: b for a, b in m.items() if a != "spend"} | {"spend_channels": list(m["spend"])} for k, m in bd["meta"].items()}},
                "proposals": [prop_view(p) for p in props], "jobs": [job_view(j) for j in active]})


@app.put(API + "/workflows/{wid}")
def edit_workflow(name: str | None = Body(None), archived: bool | None = Body(None), w=Wf, u=Usr, s=Db):
    if name and name.strip():
        W.record(s, w, u.name, "setup", "Renamed the workflow", [{"path": "name", "from": w.name, "to": name}]); w.name = name.strip()[:200]
    if archived is not None:
        w.archived = archived
    s.commit()
    return wf_card(w)


@app.put(API + "/workflows/{wid}/config/{stage}")
def put_config(stage: str, value: dict = Body(), rev: int = Body(), reason: str = Body(""), w=Wf, u=Usr, s=Db):
    if rev != w.rev:
        raise HTTPException(409, "This workflow changed since you opened it. Reload to see the change, then try again.")
    ch = W.update_stage(s, w, stage, value, u.name, reason)
    s.commit()
    return {"rev": w.rev, "changed": len(ch)}


@app.post(API + "/workflows/{wid}/approve/{stage}")
def approve(stage: str, approve: bool = Body(True), note: str = Body(""), w=Wf, u=Usr, s=Db):
    if stage not in W.STAGES:
        raise HTTPException(404, "Not found.")
    if approve:
        c = w.config
        if stage == "setup":
            miss = [v for k, v in W.REQUIRED.items() if not str(c["setup"].get(k) or "").strip()] + ([] if c["setup"]["kbqs"] else ["At least one business question"])
            if miss:
                raise ValueError(f"Still needed: {', '.join(miss)}.")
        if stage == "data" and not W.files(s, w):
            raise ValueError("Add at least one file first.")
        if stage in ("review", "features") and not w.build_id:
            raise ValueError("Build the datasets first.")
        if stage == "review" and (w.status.get("review") or {}).get("state") == "stale":
            raise ValueError("The files changed. Build the datasets again before approving.")
        if stage in ("model", "outputs", "deepdive"):
            r = results.final_or_best(s, w)
            if stage == "model" and r.build_id != w.build_id and not note.strip():
                raise ValueError("This model was fitted on older data. Fit it again, or add a note saying why it still stands.")
    st = copy.deepcopy(w.status or {})
    st[stage] = {"state": "approved", "by": u.name, "note": note} if approve else {"state": "draft"}
    w.status = st
    W.record(s, w, u.name, stage, f"{'Approved' if approve else 'Reopened'} {W.LABELS[stage].lower()}", reason=note)
    s.commit()
    return {"rev": w.rev}


# ================================================================ files
@app.post(API + "/workflows/{wid}/files")
def upload(files: list[UploadFile], w=Wf, u=Usr, s=Db):
    made, errs = [], []
    for f in files:
        try:
            with s.begin_nested():
                made += [x.name for x in W.add_file(s, w, (f.filename or "file.csv")[:250], f.file.read(), u.name)]
        except Exception as e:                                       # noqa: BLE001 one bad file must not lose the others
            errs.append(f"{f.filename}: {e if isinstance(e, ValueError) else 'could not be read. Check that it is a valid CSV or Excel file.'}")
    s.commit()
    return {"added": made, "errors": errs}


@app.post(API + "/workflows/{wid}/demo")
def demo(w=Wf, u=Usr, s=Db):
    fs = sorted(settings.DEMO_DIR.glob("*.csv"))
    if not fs:
        raise HTTPException(404, "No example data is installed.")
    if W.files(s, w):
        raise HTTPException(409, "This workflow already has files.")
    for p in fs:
        W.add_file(s, w, p.name, p.read_bytes(), u.name)
    s.commit()
    return {"added": len(fs)}


def file_of(fid: str, w=Wf, s=Db) -> File:
    f = s.get(File, fid)
    if not f or f.workflow_id != w.id:
        raise HTTPException(404, "Not found.")
    return f


@app.get(API + "/workflows/{wid}/files/{fid}/preview")
def preview(f=Depends(file_of), column: str | None = None):
    df = W.read_blob(f.blob)
    if column:
        if column not in df:
            raise HTTPException(404, "Not found.")
        vc = df[column].value_counts(dropna=False).head(100)
        return out({"values": [{"value": None if pd.isna(k) else str(k), "rows": int(n)} for k, n in vc.items()], "distinct": int(df[column].nunique())})
    return out({"columns": list(df.columns), "rows": df.head(50).astype(object).where(df.head(50).notna(), None).astype(object).map(lambda v: str(v) if isinstance(v, pd.Timestamp) else v).values.tolist()})


@app.get(API + "/workflows/{wid}/files/{fid}/duplicates")
def duplicate_preview(f=Depends(file_of)):
    df = W.read_blob(f.blob)
    mask = df.duplicated(keep=False)
    rows_to_drop = int(df.duplicated(keep="first").sum())
    repeated = df.loc[mask].head(40)
    return out({
        "duplicate_groups": int(df.loc[mask].drop_duplicates().shape[0]),
        "duplicate_rows": int(mask.sum()),
        "rows_to_drop": rows_to_drop,
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "rows": [{"row_number": int(i) + 1, "values": [None if pd.isna(v) else str(v) if isinstance(v, pd.Timestamp) else v for v in row]} for i, row in zip(repeated.index, repeated.astype(object).values.tolist())],
        "truncated": int(mask.sum()) > len(repeated),
        "decision": f.config.get("dedupe") or "keep",
    })

@app.post(API + "/workflows/{wid}/files/{fid}/retag")
def retag_file(f=Depends(file_of), w=Wf, u=Usr, s=Db):
    df = W.read_blob(f.blob)
    cfg = ingest.suggest(f.source_name or f.name, df)
    prof = ingest.profile(df, cfg)
    prof["suggested_config"] = copy.deepcopy(cfg)
    f.config = cfg
    f.profile = prof
    W.touch(w, "data", "File tags reset to automatic suggestions")
    W.record(s, w, u.name, "data", f"Reset tags for {f.name} to Beacon suggestions")
    s.commit()
    return {}

@app.put(API + "/workflows/{wid}/files/{fid}")
def put_file(config: dict = Body(), reason: str = Body(""), f=Depends(file_of), w=Wf, u=Usr, s=Db):
    W.set_file_config(s, w, f, config, u.name, reason); s.commit()
    return {}


@app.delete(API + "/workflows/{wid}/files/{fid}")
def del_file(f=Depends(file_of), w=Wf, u=Usr, s=Db):
    s.delete(f); W.touch(w, "data", "Data files changed"); W.record(s, w, u.name, "data", f"Removed {f.name}"); s.commit()
    return {}


# ================================================================ review
@app.get(API + "/workflows/{wid}/variables")
def variables(w=Wf, s=Db):
    return out(W.catalogue(s, w))


def bg(w, u, kind, fn):
    """Run fn(session, workflow, progress) in the background."""
    wid = w.id
    return {"job": jobs.start(wid, kind, u.name, lambda s, p: fn(s, s.get(Workflow, wid), p))}


@app.post(API + "/workflows/{wid}/build")
def build(w=Wf, u=Usr, s=Db):
    if not W.files(s, w):
        raise ValueError("Add your files first.")
    name = u.name
    return bg(w, u, "build", lambda s, w, p: {"build": W.build_datasets(s, w, name, p).id})


@app.get(API + "/workflows/{wid}/trends")
def trends(level: str, by: str | None = None, value: str | None = None, w=Wf, s=Db):
    p = _panel(s, w, level)
    m = np.ones(len(p.entities), bool)
    if by and value is not None:
        if by not in p.attrs:
            raise ValueError("That cut is not in the data.")
        m = p.attrs[by].astype(str).to_numpy() == value
    return out({"periods": [str(x.date()) for x in p.periods], "entities": int(m.sum()), "values": {k: v[m].sum(0).tolist() for k, v in p.values.items()}, "events": {k: v.tolist() for k, v in p.events.items()},
                "groups": {a: sorted(p.attrs[a].astype(str).unique()) for a in p.attrs if p.attrs[a].nunique() <= 60}})


@app.get(API + "/workflows/{wid}/dataset/{level}.csv")
def dataset(level: str, w=Wf, s=Db):
    b = s.get(Build, w.build_id) if w.build_id else None
    if level not in ("hcp", "dma") or not b or not getattr(b, level):
        raise HTTPException(404, "Not found.")
    return Response(W.read_blob(getattr(b, level)).to_csv(index=False), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="beacon_{level}_dataset.csv"'})


def _panel(s, w, level):
    ps = W.prepared(s, w.build_id, w.config["features"])
    if level not in ps:
        raise ValueError(f"There is no {level.upper()} dataset.")
    return ps[level]


# ================================================================ features
@app.get(API + "/workflows/{wid}/eda")
def eda(w=Wf, s=Db):
    f = w.config["features"]; ps = W.prepared(s, w.build_id, f); meta = results.build_info(s, w)["meta"]
    d = {"advice": F.level_advice(ps, {k: [n for n in meta[k]["native"] if n in meta[k]["channels"]] if k in f["stages"] else [] for k in ps})}
    d["levels"] = {k: {"correlations": F.correlations(ps[k], [c for c in st["channels"] if c["use"]], f["target"]), "outliers": F.outliers(ps[k], [f["target"], *[c["name"] for c in st["channels"] if c["use"]]])}
                   for k, st in f["stages"].items() if k in ps and any(c["use"] for c in st["channels"])}
    return out(d)


@app.post(API + "/workflows/{wid}/lab/preview")
def lab_preview(level: str = Body(), channel: str = Body(), transform: dict = Body(), entity: str | None = Body(None), w=Wf, s=Db):
    st = w.config["features"]["stages"][level]
    c = next(c for c in st["channels"] if c["name"] == channel)
    return out(F.preview(_panel(s, w, level), {**c, "transform": transform}, entity))


@app.post(API + "/workflows/{wid}/lab/test")
def lab_test(level: str = Body(), channel: str = Body(), transform: dict | None = Body(None), grid: dict | None = Body(None), w=Wf, s=Db):
    t = Tools(s, w, "features", "")
    p, sp, oc = t._spec(level)
    for c in sp["channels"]:
        if c["name"] == channel and transform:
            c["transform"] = tf.clean_transform(transform)
    r = F.test_channel(p, sp, channel, oc, grid)
    r["seasons"] = None
    return out(r)


# ================================================================ models
@app.get(API + "/workflows/{wid}/runs")
def list_runs(w=Wf, s=Db):
    return out(results.leaderboard(s, w))


@app.get(API + "/workflows/{wid}/recipe")
def get_recipe(w=Wf, s=Db):
    rec = W.recipe(w)
    prior = {p["channel"]: p for p in results.context(w)["profile"]}
    return out({"recipe": rec, "priors": {sp["level"]: results.priors_from_profile(sp, prior) for sp in rec["stages"]}, "candidates": [{"name": n, "why": y} for n, _, y in results.candidate_recipes(w)]})


def run_of(rid: str, w=Wf, s=Db) -> Run:
    r = s.get(Run, rid)
    if not r or r.workflow_id != w.id:
        raise HTTPException(404, "Not found.")
    return r


@app.get(API + "/workflows/{wid}/runs/{rid}")
def get_run(r=Depends(run_of), w=Wf, s=Db):
    return out(results.run_view(s, w, r, True))


@app.post(API + "/workflows/{wid}/runs")
def new_run(name: str = Body(), recipe: dict = Body(), why: str = Body(""), w=Wf, u=Usr, s=Db):
    if not w.build_id:
        raise ValueError("Build the datasets first.")
    rec = {"stages": [M.clean_spec(sp) for sp in recipe.get("stages") or []], "features": recipe.get("features") or {}}
    if not rec["stages"]:
        raise ValueError("Pick at least one level to model.")
    for sp in rec["stages"]:
        d, t = int((sp["params"] or {}).get("draws") or 1000), int((sp["params"] or {}).get("tune") or 1000)
        if not (100 <= d <= 5000 and 200 <= t <= 5000):
            raise ValueError("Draws must be 100 to 5,000 and warm-up 200 to 5,000.")
    who = u.name

    def go(s, w, p):
        r = save_run(s, w, name, rec, "manual", who, why, p)
        W.record(s, w, who, "model", f"Fitted {r.name}", reason=why)
        if (w.status.get("model") or {}).get("state") in (None, "stale"):
            W.touch(w, "model", "", False)
        return {"run": r.id, "name": r.name}
    return bg(w, u, "fit", go)


@app.post(API + "/workflows/{wid}/runs/search")
def search_runs(names: list[str] = Body(embed=True), w=Wf, u=Usr, s=Db):
    if not w.build_id:
        raise ValueError("Build the datasets first.")
    who = u.name

    def go(s, w, p):
        c = results.candidate_recipes(w, names)
        done, bad = [], []
        for i, (n, rec, why) in enumerate(c):
            try:
                r = save_run(s, w, n, rec, "search", who, why, lambda f, m, i=i, n=n: p((i + f) / len(c), f"{n}: {m}")); s.commit(); done.append(r.name)
            except ValueError as e:
                bad.append(f"{n}: {e}")
        W.record(s, w, who, "model", f"Fitted {len(done)} candidate models")
        return {"fitted": done, "skipped": bad}
    return bg(w, u, "search", go)


@app.put(API + "/workflows/{wid}/runs/{rid}")
def edit_run(name: str | None = Body(None), archived: bool | None = Body(None), why: str | None = Body(None), overrides: dict | None = Body(None), r=Depends(run_of), w=Wf, u=Usr, s=Db):
    if name and name.strip() and name != r.name:
        if name in {x.name for x in results.runs(s, w, True)}:
            raise ValueError("Another model has this name.")
        r.name = name.strip()[:200]
    if why is not None:
        r.why = why
    if archived is not None:
        if archived and w.final_run_id == r.id:
            raise ValueError("This is the final model. Choose another one first.")
        r.archived = archived
        W.record(s, w, u.name, "model", f"{'Archived' if archived else 'Restored'} {r.name}")
    if overrides is not None:
        for k, o in overrides.items():
            if not str(o.get("note") or "").strip():
                raise ValueError("Give a reason for changing a rating.")
        W.record(s, w, u.name, "model", f"Changed check ratings on {r.name}", W.diff(r.overrides, overrides), "; ".join(o["note"] for o in overrides.values()))
        r.overrides = overrides
    s.commit()
    return {}


@app.post(API + "/workflows/{wid}/runs/{rid}/final")
def final(reason: str = Body(embed=True), r=Depends(run_of), w=Wf, u=Usr, s=Db):
    if r.status != "done":
        raise ValueError("This model did not finish.")
    if not reason.strip():
        raise ValueError("Say in a few words why this model was chosen.")
    W.choose_final(s, w, r, u.name, reason); s.commit()
    return {}


@app.get(API + "/workflows/{wid}/benchmarks")
def wf_bench(w=Wf, s=Db):
    ch = [c["name"] for st in w.config["features"]["stages"].values() for c in st["channels"] if c["use"]]
    return out(benchmarks.view(s, ch, w.config["model"]["benchmark"]))


@app.get(API + "/benchmarks")
def bench_list(_=Depends(auth.admin), s=Db):
    return [{"id": b.id, "name": b.name, "rows": len(b.rows), "author": b.author, "created_at": iso(b.created_at)} for b in s.scalars(select(Benchmark))]


@app.post(API + "/benchmarks")
def bench_add(file: UploadFile, a=Depends(auth.admin), s=Db):
    try:
        rows = benchmarks.parse(file.file.read())
    except ValueError:
        raise
    except Exception:                                                # noqa: BLE001
        raise ValueError("The file could not be read. Use an .xlsx workbook.")
    s.add(Benchmark(name=file.filename or "Benchmarks", author=a.name, rows=rows)); s.commit()
    return {"rows": len(rows)}


@app.delete(API + "/benchmarks/{bid}")
def bench_del(bid: str, _=Depends(auth.admin), s=Db):
    b = s.get(Benchmark, bid)
    if b:
        s.delete(b); s.commit()
    return {}


# ================================================================ results
def _res(s, w, run=None):
    r = results.final_or_best(s, w, run)
    st, ps = W.stages_of(s, r)
    return r, st, ps, w.config["outputs"], W.econ(w)


@app.get(API + "/workflows/{wid}/results")
def get_results(run: str | None = None, w=Wf, s=Db):
    r, st, _, o, e = _res(s, w, run)
    sm = O.summary(st, e, o["start"], o["end"])
    p = st[0][0].periods[st[0][0].window(*r.results[0]["window"])]
    yrs = []
    end = pd.Timestamp(o["end"]) if o["end"] else p[-1]
    q = [x for x in p if x <= end]
    n = 12 if st[0][0].freq == "month" else 52
    if len(q) >= 2 * n:
        yrs = [{"label": "Previous year", "start": str(q[-2 * n].date()), "end": str(q[-n - 1].date())}, {"label": "Latest year", "start": str(q[-n].date()), "end": str(q[-1].date())}]
    return out({"run": {"id": r.id, "name": r.name}, "summary": sm, "curves": O.curves(st, e, o["adjustments"], o["start"], o["end"]), "compare": O.compare_periods(st, e, yrs) if yrs else [],
                "periods": [str(x.date()) for x in p], "score": results.run_view(s, w, r)["score"], "stages": [{"level": x["spec"]["level"], "spec": x["spec"], "carryover": x["carryover"]} for x in r.results]})


@app.post(API + "/workflows/{wid}/scenario")
def scen(plan: dict | None = Body(None), budget: float | None = Body(None), limits: dict | None = Body(None), w=Wf, s=Db):
    _, st, _, o, e = _res(s, w)
    cv = O.curves(st, e, o["adjustments"], o["start"], o["end"])
    return out(O.optimise(cv, budget, limits or {}, e) if budget else O.scenario(cv, plan or {}, e))


@app.get(API + "/workflows/{wid}/export.xlsx")
def xlsx(w=Wf, s=Db):
    r, st, _, o, e = _res(s, w)
    sm = O.summary(st, e, o["start"], o["end"]); cv = O.curves(st, e, o["adjustments"], o["start"], o["end"]); v = results.run_view(s, w, r, True)
    ser = sm["series"]
    checks = [{"component": k, "weight": c["weight"], "check": x["name"], "rating": x["rating"], "detail": x["detail"], "changed by a person": x.get("note", "")} for k, c in v["score"]["components"].items() for x in c["checks"]]
    spec = [{"level": x["spec"]["level"], "model type": x["spec"]["family"], "entity effect": x["spec"]["entity_effect"], "channel": c["name"], "normalised by": c["per"], "adstock and saturation": tf.describe(c["transform"]), "scale": c["transform"]["scale"], **{f"param {k}": q for k, q in c["transform"]["params"].items()}} for x in r.results for c in x["spec"]["channels"]]
    log = [{"when": iso(x.created_at), "who": x.actor, "stage": W.LABELS.get(x.stage, x.stage), "what": x.action, "reason": x.reason, "changes": "; ".join(f"{c['path']}: {c['from']} to {c['to']}" for c in x.changes)[:2000]} for x in s.scalars(select(Log).where(Log.workflow_id == w.id).order_by(Log.created_at))]
    about = [("Workflow", w.name), ("Model", r.name), ("Period", " to ".join(sm["period"])), ("Total sales", sm["total_sales"]), ("Promotion share %", sm["promotion_pct"]), ("Baseline share %", sm["baseline_pct"]), ("Value per unit", sm["value_per_unit"]),
             ("Score", v["score"]["total"]), ("Score note", v["score"]["note"]), ("Ranges", "90% ranges for the chosen settings. They do not cover the choice of model or transformation."), ("Commentary", o["commentary"])]
    b = export.workbook([("Summary", pd.DataFrame(about, columns=["Item", "Value"])), ("Impact and ROI", pd.DataFrame(sm["rows"])), ("By period", pd.DataFrame({"period": ser["period"], "actual": ser["actual"], "baseline": ser["baseline"], **ser["components"]})),
                         ("Response curves", pd.DataFrame([{"channel": c["channel"], "manually adjusted": c["adjusted"], **p} for c in cv for p in c["points"]])), ("Model settings", pd.DataFrame(spec)), ("Score checks", pd.DataFrame(checks)),
                         ("Coefficients", pd.DataFrame([{"level": x["spec"]["level"], **c} for x in r.results for c in x["coefs"]])), ("Decision log", pd.DataFrame(log))])
    return Response(b, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition": 'attachment; filename="beacon_results.xlsx"'})


@app.get(API + "/workflows/{wid}/cut")
def cut(level: str, by: str, w=Wf, s=Db):
    _, st, _, o, e = _res(s, w)
    p, r = next(((p, r) for p, r in st if p.level == level), (None, None))
    if r is None:
        raise ValueError(f"The final model has no {level.upper()} part.")
    return out(O.cut(p, r, by, e, o["start"], o["end"]))


@app.post(API + "/workflows/{wid}/segment-test")
def seg(level: str = Body(), by: str = Body(), w=Wf, u=Usr, s=Db):
    _res(s, w)

    def go(s, w, prog):
        r, st, ps, *_ = _res(s, w)
        p, x = next((p, x) for p, x in st if p.level == level)
        return clean(O.segment_test(p, x["spec"], by, W.outcome_for(ps, x["spec"], r.results), prog))
    return bg(w, u, "segment", go)


@app.get(API + "/workflows/{wid}/subtypes")
def subtypes(channel: str, category: str, w=Wf, s=Db):
    v = next((v for v in w.config["review"]["variables"] if v["name"] == channel and v["use"]), None)
    f = s.get(File, v["file_id"]) if v else None
    if not f:
        raise ValueError("The source file for this channel is not available.")
    r, st, _, o, e = _res(s, w)
    sm = O.summary(st, e, o["start"], o["end"])
    row = next((x for x in sm["rows"] if x["channel"] == channel), None)
    if not row:
        raise ValueError("This channel is not in the final model.")
    from .data import ard
    fl = [{"id": x.id, "name": x.name, "config": x.config, "df": W.read_blob(x.blob)} for x in W.files(s, w) if x.id == f.id or x.config["kind"] == "event_details"]
    src = next(x for x in ard.link_details(fl)[0] if x["id"] == f.id)
    cfg, sc = src["config"], v.get("spend_column")
    df, _ = ard.clean(src["df"], cfg)
    if sc and cfg.get("share_spend"):               # one cost per event, shared over its attendees
        df = df.assign(**{sc: pd.to_numeric(df[sc], errors="coerce") / df.groupby(cfg["share_spend"])[sc].transform("size")})
    d = pd.to_datetime(df[ard._one(cfg, "date")], errors="coerce", format="mixed")
    df = df[(d >= pd.Timestamp(sm["period"][0])) & (d < pd.Timestamp(sm["period"][1]) + (pd.offsets.MonthBegin(1) if st[0][0].freq == "month" else pd.Timedelta(days=7)))]
    if category not in df or cfg["columns"].get(category, {}).get("role") not in ("category", "attribute"):
        raise ValueError("That column cannot be used as a cut.")
    return out(O.subtype_split(df, category, None if v["column"] == "__count__" else v["column"], sc, row["contribution"], e["value_per_unit"]))


# ================================================================ agents
def prop_view(p):
    return {"id": p.id, "stage": p.stage, "agent": p.agent, "engine": p.engine, "summary": p.summary, "items": p.items, "open": p.open, "created_at": iso(p.created_at)}


@app.get(API + "/workflows/{wid}/messages")
def messages(stage: str, w=Wf, s=Db):
    return [{"id": m.id, "role": m.role, "author": m.author, "text": m.text, "meta": m.meta, "created_at": iso(m.created_at)} for m in s.scalars(select(Message).where(Message.workflow_id == w.id, Message.stage == stage).order_by(Message.created_at))]


@app.post(API + "/workflows/{wid}/agent")
def agent(stage: str = Body(), message: str = Body("", max_length=8000), use_rules: bool = Body(False), w=Wf, u=Usr, s=Db):
    if stage not in definitions.STAGES:
        raise HTTPException(404, "Not found.")
    ai = factory.status()
    live = ai["on"] and not use_rules               # without a provider, the fixed checks run and are labelled as such
    if message.strip() and not live:
        raise ValueError("The fixed checks cannot answer a question. Ask the agent instead." if ai["on"] else f"Questions need the AI agent. {ai['problem']} The rule-based checks work without it.")
    engine = ai["provider"] if live else "rules"
    text = message.strip() or definitions.ASK[stage]
    title, names, _ = definitions.STAGES[stage]
    hist = []
    for m in s.scalars(select(Message).where(Message.workflow_id == w.id, Message.stage == stage).order_by(Message.created_at.desc()).limit(12)):
        if m.meta.get("engine") != "rules":
            hist.insert(0, {"role": "assistant" if m.role == "assistant" else "user", "content": m.text})
    while hist and hist[0]["role"] != "user":
        hist.pop(0)
    if live or message.strip():
        s.add(Message(workflow_id=w.id, stage=stage, role="user", author=u.name, text=text, meta={"engine": engine}))
    s.commit()
    who = u.name

    def go(s, w, p):
        t = Tools(s, w, stage, who, p)
        try:
            if live:
                r = core.run(definitions.system(stage), t.specs(names), _alternate(hist), text, p)
                factory.note_run()
            else:
                r = {"text": rules.run(t, stage, p)}
        except core.AgentError as e:
            factory.note_run(e.kind, str(e))
            s.add(Message(workflow_id=w.id, stage=stage, role="assistant", author=title, text=str(e), meta=clean({"engine": engine, "failed": True, "kind": e.kind, **e.meta}))); s.commit()
            raise
        pid = None
        if t.items:
            for old in s.scalars(select(Proposal).where(Proposal.workflow_id == w.id, Proposal.stage == stage, Proposal.open)):
                old.open = False
                old.items = [{**i, "status": "replaced" if i["status"] == "open" else i["status"]} for i in old.items]
            q = Proposal(workflow_id=w.id, stage=stage, agent=title, engine=engine, summary=t.summary, items=clean(t.items)); s.add(q); s.flush(); pid = q.id
        s.add(Message(workflow_id=w.id, stage=stage, role="assistant", author=title, text=r["text"], meta=clean({"engine": engine, "proposal": pid, **{k: v for k, v in r.items() if k != "text"}})))
        return {"proposal": pid}
    return bg(w, u, f"agent:{stage}", go)


def _alternate(h):
    o = []
    for m in h:
        if o and o[-1]["role"] == m["role"]:
            o[-1] = {"role": m["role"], "content": o[-1]["content"] + "\n\n" + m["content"]}
        else:
            o.append(m)
    if o and o[-1]["role"] == "user":
        o.append({"role": "assistant", "content": "(No answer was given.)"})
    return o


@app.post(API + "/workflows/{wid}/proposals/{pid}")
def decide(pid: str, decisions: dict = Body(embed=True), w=Wf, u=Usr, s=Db):
    """decisions: {item id: {action: accept|reject, value?, reason?}}"""
    p = s.get(Proposal, pid)
    if not p or p.workflow_id != w.id:
        raise HTTPException(404, "Not found.")
    items = copy.deepcopy(p.items)
    take = []
    for it in items:
        d = decisions.get(it["id"])
        if not d or it["status"] != "open":
            continue
        if d["action"] == "accept":
            if "value" in d and d["value"] != it["to"]:
                it.update(suggested=it["to"], to=d["value"]); check_item(s, w, it); it["status"] = "edited"
            else:
                it["status"] = "accepted"
            take.append(it)
        else:
            it["status"] = "rejected"
            W.record(s, w, u.name, p.stage, f"Rejected: {it['label']}", reason=d.get("reason", ""))
    for it in take:
        src = "fixed rules" if p.engine == "rules" else f"the {factory.LABELS.get(p.engine, p.engine)} agent"
        W.apply_items(s, w, p.stage, [it], u.name, True, f"{it['reason']} (suggested by {src}{', edited' if it['status'] == 'edited' else ''}, accepted by {u.name})")
    p.items = items
    p.open = any(i["status"] == "open" for i in items)
    s.commit()
    return {"rev": w.rev, "applied": len(take)}


# ================================================================ versions, log, jobs, meta
@app.get(API + "/workflows/{wid}/log")
def get_log(w=Wf, s=Db):
    return [{"id": x.id, "at": iso(x.created_at), "actor": x.actor, "by_agent": x.by_agent, "stage": x.stage, "action": x.action, "changes": x.changes, "reason": x.reason} for x in s.scalars(select(Log).where(Log.workflow_id == w.id).order_by(Log.created_at.desc()).limit(500))]


def snapshot(s, w):
    r = s.get(Run, w.final_run_id) if w.final_run_id else None
    sm = None
    if r and r.status == "done":
        q = results.run_view(s, w, r)
        sm = {"model": r.name, "score": q["score"]["total"], "promotion_pct": q["summary"]["promotion_pct"], "rows": q["summary"]["rows"]}
    return clean({"config": w.config, "status": w.status, "build_id": w.build_id, "final_run_id": w.final_run_id, "files": {f.id: f.config for f in W.files(s, w)}, "result": sm})


@app.get(API + "/workflows/{wid}/versions")
def versions(w=Wf, s=Db):
    return [{"id": v.id, "name": v.name, "note": v.note, "author": v.author, "at": iso(v.created_at), "result": v.snapshot.get("result")} for v in s.scalars(select(Version).where(Version.workflow_id == w.id).order_by(Version.created_at.desc()))]


@app.post(API + "/workflows/{wid}/versions")
def save_version(name: str = Body(), note: str = Body(""), w=Wf, u=Usr, s=Db):
    s.add(Version(workflow_id=w.id, name=name.strip()[:200] or "Version", note=note, author=u.name, snapshot=snapshot(s, w)))
    W.record(s, w, u.name, "setup", f"Saved version {name}", reason=note); s.commit()
    return {}


@app.get(API + "/workflows/{wid}/versions/{vid}/diff")
def version_diff(vid: str, w=Wf, s=Db):
    v = s.get(Version, vid)
    if not v or v.workflow_id != w.id:
        raise HTTPException(404, "Not found.")
    return out(W.diff(v.snapshot["config"], w.config)[:300])


@app.post(API + "/workflows/{wid}/versions/{vid}/restore")
def restore(vid: str, w=Wf, u=Usr, s=Db):
    v = s.get(Version, vid)
    if not v or v.workflow_id != w.id:
        raise HTTPException(404, "Not found.")
    s.add(Version(workflow_id=w.id, name=f"Before restoring {v.name}"[:200], note="Saved automatically", author=u.name, snapshot=snapshot(s, w)))
    q = copy.deepcopy(v.snapshot)
    base = W.blank_config()
    w.config = {k: {**base[k], **q["config"].get(k, {})} for k in base}
    w.status, w.build_id = q["status"], q["build_id"]
    r = s.get(Run, q["final_run_id"]) if q["final_run_id"] else None
    w.final_run_id = r.id if r else None
    if r:
        r.archived = False
    now = {f.id: f for f in W.files(s, w)}
    for fid, c in q["files"].items():
        if fid in now:
            now[fid].config = c; now[fid].profile = ingest.profile(W.read_blob(now[fid].blob), c)
    note = "" if set(now) == set(q["files"]) else "The list of files has changed since that version. The joined data and models are the saved ones."
    W.record(s, w, u.name, "setup", f"Restored version {v.name}", reason=note); s.commit()
    return {"note": note}


@app.get(API + "/workflows/{wid}/jobs/{jid}")
def get_job(jid: str, w=Wf, s=Db):
    j = s.get(Job, jid)
    if not j or j.workflow_id != w.id:
        raise HTTPException(404, "Not found.")
    return out(job_view(j))


@app.get(API + "/meta")
def meta(u=Usr):
    return {"families": M.FAMILIES, "entity_effects": M.ENTITY_EFFECTS, "saturations": tf.SATURATIONS, "default_transform": tf.DEFAULT_TRANSFORM, "grid": F.DEFAULT_GRID, "roles": ingest.ROLES, "kinds": ingest.KINDS,
            "stages": [{"id": k, "label": W.LABELS[k], "agent": definitions.STAGES[k][0], "ask": definitions.ASK[k]} for k in W.STAGES], "ai": factory.status()}


@app.get(API + "/ai/status")
def ai_status(u=Usr):
    return factory.status(check=True)


@app.get("/healthz")
def health(s=Db):
    s.execute(select(1))
    return {"ok": True}


@app.get("/{path:path}", include_in_schema=False)
def web(path: str):
    if path.startswith("api/"):
        raise HTTPException(404, "Not found.")
    root = settings.WEB_DIR.resolve()
    p = (root / path).resolve()
    if path and p.is_relative_to(root) and p.is_file():
        return FileResponse(p, headers={"Cache-Control": "public, max-age=31536000, immutable"} if "assets/" in path else None)
    if not (root / "index.html").exists():
        raise HTTPException(503, "The web app is not built. Run npm run build in the web folder.")
    return FileResponse(root / "index.html", headers={"Cache-Control": "no-cache"})
