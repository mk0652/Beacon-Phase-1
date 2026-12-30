"""The whole workflow through the API, on the ten example files."""
import io, time
import openpyxl, pytest
from fastapi.testclient import TestClient
from backend.main import app

from helpers import H, get, wait


def test_example_files_join(c, w):
    g = get(c, w)
    assert len(g["files"]) == 11
    assert all(r["status"] == "pass" for r in g["build"]["reconciliation"])
    st = g["config"]["features"]["stages"]
    assert len(st["hcp"]["channels"]) == 4 and len(st["dma"]["channels"]) == 5
    assert g["config"]["features"]["target"] == "trx"
    v = {x["name"]: x for x in g["config"]["review"]["variables"]}
    assert v["trx"]["use"] and v["speaker"]["spend_column"] == "actual_cost" and v["hcp_display_impressions"]["use"] and v["dtc_display_impressions"]["use"]
    assert st["hcp"]["controls"]["seasonality"] == "period" and st["dma"]["channels"][0]["per"] == "modelled_hcps"      # 19 months
    t = {l: get(c, w, f"/trends?level={l}")["values"]["trx"] for l in ("hcp", "dma")}
    assert abs(sum(t["hcp"]) / sum(t["dma"]) - 1) < 1e-9


def test_full_flow(c, w):
    q = wait(c, w, c.post(f"/api/workflows/{w}/agent", json={"stage": "features"})); assert q["status"] == "done", q
    p = [p for p in get(c, w)["proposals"] if p["stage"] == "features"][0]
    ids = [i for i in p["items"] if i["path"].endswith("transform")]
    assert ids and p["engine"] == "rules"
    dec = {ids[0]["id"]: {"action": "accept", "value": {**ids[0]["to"], "window": 3}}, **{i["id"]: {"action": "accept"} for i in ids[1:]}}
    r = c.post(f"/api/workflows/{w}/proposals/{p['id']}", json={"decisions": dec}); assert r.status_code == 200, r.text
    f = get(c, w)["config"]["features"]["stages"]
    lev, n = ids[0]["path"].split("/")[2], ids[0]["path"].split("/")[4]
    assert next(x for x in f[lev]["channels"] if x["name"] == n)["transform"]["window"] == 3
    assert any("edited" in l["reason"] and l["by_agent"] for l in get(c, w, "/log"))
    # a manual change reaches the next model
    rec = get(c, w, "/recipe")["recipe"]
    sp = next(s for s in rec["stages"] if s["level"] == lev)
    assert next(x for x in sp["channels"] if x["name"] == n)["transform"]["window"] == 3
    q = wait(c, w, c.post(f"/api/workflows/{w}/runs", json={"name": "Mine", "recipe": rec})); assert q["status"] == "done", q
    q = wait(c, w, c.post(f"/api/workflows/{w}/runs/search", json={"names": ["Ridge", "OLS, straight trend"]})); assert len(q["result"]["fitted"]) == 2, q
    lb = get(c, w, "/runs"); assert len(lb) == 3 and lb[0]["score"]["total"] >= lb[1]["score"]["total"]
    rid = q0 = next(x["id"] for x in lb if x["name"] == "Mine")
    assert c.post(f"/api/workflows/{w}/runs/{rid}/final", json={"reason": ""}).status_code == 422
    assert c.post(f"/api/workflows/{w}/runs/{rid}/final", json={"reason": "Best sense"}).status_code == 200
    r = get(c, w, "/results")
    s = r["summary"]; assert abs(s["promotion_pct"] + s["baseline_pct"] - 100) < 1e-9
    ser = s["series"]; assert abs(ser["baseline"][3] + sum(v[3] for v in ser["components"].values()) - ser["actual"][3]) < 1e-6 * ser["actual"][3]
    for row, cv in ((row, next(k for k in r["curves"] if k["channel"] == row["channel"])) for row in s["rows"]):
        assert abs(cv["points"][10]["units"] - row["contribution"]) < 1e-6 * abs(row["contribution"])      # the curve passes through the reported result
    d = get(c, w, "/subtypes?channel=speaker&category=program_type")        # a column that lives in the event table
    sp = next(x for x in s["rows"] if x["channel"] == "speaker"); assert abs(sum(x["spend"] for x in d) / sp["spend"] - 1) < 1e-6
    tot = sum(x["spend"] for x in s["rows"])
    o = c.post(f"/api/workflows/{w}/scenario", json={"budget": tot}).json(); assert o["units_new"] >= o["units_now"] and abs(o["spend_new"] / tot - 1) < 1e-3
    assert get(c, w, "/cut?level=hcp&by=specialty")["rows"]
    assert wait(c, w, c.post(f"/api/workflows/{w}/segment-test", json={"level": "hcp", "by": "specialty"}))["status"] == "done"
    x = c.get(f"/api/workflows/{w}/export.xlsx"); assert "Decision log" in openpyxl.load_workbook(io.BytesIO(x.content)).sheetnames
    # changing the setup value reprices at once
    g = get(c, w); c.put(f"/api/workflows/{w}/config/setup", json={"rev": g["rev"], "value": {"value_per_unit": 780}})
    r2 = get(c, w, "/results"); assert abs(r2["summary"]["rows"][0]["roi"] / s["rows"][0]["roi"] - 2) < 1e-9
    assert get(c, w)["status"]["setup"]["state"] == "draft"


def test_versions_and_stale(c, w):
    for st in ("review", "features"):
        assert c.post(f"/api/workflows/{w}/approve/{st}", json={"approve": True}).status_code == 200
    c.post(f"/api/workflows/{w}/versions", json={"name": "V1"})
    g = get(c, w); f = g["config"]["features"]; f["stages"]["hcp"]["channels"][0]["use"] = False
    assert c.put(f"/api/workflows/{w}/config/features", json={"rev": g["rev"], "value": f}).status_code == 200
    g = get(c, w); assert g["status"]["model"]["state"] == "stale"
    v = get(c, w, "/versions")[0]
    assert c.post(f"/api/workflows/{w}/versions/{v['id']}/restore").status_code == 200
    g = get(c, w); assert g["config"]["features"]["stages"]["hcp"]["channels"][0]["use"] and g["status"]["features"]["state"] == "approved"


@pytest.mark.parametrize("stage", ["setup", "data", "review", "outputs", "deepdive"])
def test_rules_run_everywhere(c, w, stage):
    assert wait(c, w, c.post(f"/api/workflows/{w}/agent", json={"stage": stage}))["status"] == "done"
    m = get(c, w, f"/messages?stage={stage}"); assert m[-1]["text"] and m[-1]["meta"]["engine"] == "rules"


def test_copy_workflow(c, w):
    b = get(c, w)["brand_id"]
    n = c.post("/api/workflows", json={"name": "Copy", "brand_id": b, "copy_of": w}).json()["id"]
    assert abs(get(c, n, "/results")["summary"]["promotion_pct"] - get(c, w, "/results")["summary"]["promotion_pct"]) < 1e-9
    assert all(v["file_id"] in {f["id"] for f in get(c, n)["files"]} for v in get(c, n)["config"]["review"]["variables"])


def test_access(c, w):
    c.post("/api/users", json={"email": "b@example.com", "name": "Ben", "password": "long-enough-2"})
    with TestClient(app, headers=H) as o:
        assert o.get(f"/api/workflows/{w}").status_code == 401
        assert o.post("/api/auth/login", json={"email": "b@example.com", "password": "long-enough-2"}).status_code == 200
        assert o.get(f"/api/workflows/{w}").status_code == 404 and o.get("/api/users").status_code == 403 and o.get("/api/home").json()["workflows"] == []
        assert o.post("/api/auth/logout", headers={"x-beacon": "0"}).status_code == 200
        codes = [o.post("/api/auth/login", json={"email": "b@example.com", "password": "wrong"}).status_code for _ in range(9)]
        assert codes[0] == 401 and codes[-1] == 429
    with TestClient(app) as o:
        for p in ("/..%2f..%2fbackend%2fsettings.py", "/%2e%2e/%2e%2e/etc/passwd", "/../.dev_secret"):
            assert "JWT" not in o.get(p).text and "root:" not in o.get(p).text


def test_bad_inputs(c, w):
    r = c.post(f"/api/workflows/{w}/files", files=[("files", ("x.csv", b"")), ("files", ("y.pdf", b"%PDF"))]).json(); assert len(r["errors"]) == 2
    g = get(c, w); f = g["config"]["features"]; f["stages"]["hcp"]["channels"][0]["transform"]["alpha"] = 1.4
    r = c.put(f"/api/workflows/{w}/config/features", json={"rev": g["rev"], "value": f}); assert r.status_code == 422 and "decay" in r.json()["detail"]
