"""OpenAI provider: the real SDK against a local HTTP stand-in, first on its own, then through the whole app."""
import json, logging, os, subprocess, sys
from pathlib import Path
import pytest
from backend import settings
from backend.db import Proposal, Session
from backend.agents import core, definitions
from backend.agents.providers import base as B, factory
from backend.agents.providers.anthropic import AnthropicProvider
from backend.agents.providers.openai import OpenAIProvider, function_tool
from backend.agents.tools import Tools
from openai_stub import KEY, Stub, call, fail, refusal, resp, slow, text, think
from helpers import get, wait

SPEC = lambda n, props=None, **k: {"name": n, "description": f"About {n}", "input_schema": {"type": "object", "properties": props or {}, "additionalProperties": False, **k}}


@pytest.fixture
def ai(monkeypatch):
    st = Stub()
    monkeypatch.setenv("OPENAI_API_KEY", KEY); monkeypatch.setenv("OPENAI_BASE_URL", st.url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1"); monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(settings, "AGENTS_ON", True); monkeypatch.setattr(settings, "LLM_PROVIDER", "openai")
    factory._seen.update(until=0.0, state="configured", problem="")
    yield st
    st.close()


def go(tools=(), history=(), **k):
    return core.run("SYSTEM", list(tools), list(history), "go", **k)


def failure(ai, *answers):
    ai.answers = list(answers)
    with pytest.raises(core.AgentError) as e:
        go([{"spec": SPEC("x"), "fn": lambda: pytest.fail("a tool ran")}])
    assert KEY not in str(e.value)
    return e.value


# ---------------------------------------------------------------- set-up
def test_provider_starts_from_settings(ai, monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_MODEL", "some-model"); monkeypatch.setattr(settings, "LLM_TIMEOUT_SECONDS", 77)
    p = factory.get_provider()
    assert isinstance(p, OpenAIProvider) and p.model == "some-model" and not p.problem()
    assert p.client().timeout == 77 and p.client().max_retries == settings.LLM_MAX_RETRIES
    monkeypatch.setattr(settings, "LLM_PROVIDER", "anthropic"); assert isinstance(factory.get_provider(), AnthropicProvider)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "nope"); assert factory.status()["state"] == "not_configured" and "nope" in factory.status()["problem"]
    monkeypatch.setattr(settings, "LLM_PROVIDER", "openai"); monkeypatch.setattr(settings, "OPENAI_REASONING_EFFORT", "huge"); assert "OPENAI_REASONING_EFFORT" in factory.status()["problem"]


def test_environment_defaults_and_bad_values():
    def read(**env):
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI", "LLM_", "ANTHROPIC"))}
        code = "import sys; from backend import settings as s; from backend.agents.providers import factory; import backend.main; print(s.LLM_PROVIDER, s.OPENAI_MODEL, s.OPENAI_REASONING_EFFORT, s.LLM_MAX_TOOL_ROUNDS, 'anthropic' in sys.modules)"
        return subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parent.parent, env={**clean, **env}, capture_output=True, text=True)
    assert read().stdout.split() == read(OPENAI_MODEL="", LLM_MAX_TOOL_ROUNDS="", LLM_PROVIDER="").stdout.split() == ["openai", "gpt-6.2-sol", "medium", "24", "False"]
    assert read(OPENAI_MODEL="m2", OPENAI_REASONING_EFFORT="high", LLM_MAX_TOOL_ROUNDS="5").stdout.split()[1:4] == ["m2", "high", "5"]
    assert "LLM_MAX_TOOL_ROUNDS must be" in read(LLM_MAX_TOOL_ROUNDS="many").stderr


def test_missing_key(ai, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", " ")
    s = factory.status(check=True); assert not s["on"] and s["state"] == "not_configured" and "OPENAI_API_KEY" in s["problem"]
    with pytest.raises(core.AgentError) as e:
        go()
    assert e.value.kind == "setup" and not ai.requests and not ai.lookups


def test_status_check(ai):
    assert factory.status()["state"] == "configured" and not ai.lookups             # no claim before it is tried
    assert factory.status(check=True)["state"] == "connected" and factory.status(check=True)["state"] == "connected" and ai.lookups == 1
    factory._seen["until"] = 0.0; ai.lookup = fail(401, "invalid_api_key")
    s = factory.status(check=True); assert s["on"] and s["state"] == "unavailable" and KEY not in json.dumps(s)
    factory._seen["until"] = 0.0; ai.lookup = fail(403); assert factory.status(check=True)["state"] == "configured"


# ---------------------------------------------------------------- calls and tools
def test_plain_answer(ai):
    ai.answers = [resp(think(), text("Working on it.", "commentary"), text("Hello."))]
    r = go(history=[{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    assert r["text"] == "Hello." and r["model"] == "stub-model-1" and r["provider"] == "openai" and r["rounds"] == 0
    assert r["usage"] == {"input": 100, "cached": 40, "output": 20, "reasoning": 8}
    q = ai.requests[0]
    assert q["path"] == "/v1/responses" and q["auth"] == f"Bearer {KEY}" and q["store"] is False and q["instructions"] == "SYSTEM"
    assert q["reasoning"] == {"effort": "medium"} and q["model"] == settings.OPENAI_MODEL
    assert [m["role"] for m in q["input"]] == ["user", "assistant", "user"]


def test_effort_can_be_left_out(ai, monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_REASONING_EFFORT", "off"); ai.answers = [resp(text("Ok"))]; go()
    assert "reasoning" not in ai.requests[0] and "include" not in ai.requests[0]


def test_tools_keep_name_description_and_schema():
    t = Tools(None, None, "features", "a"); n = 0
    for _, names, _ in definitions.STAGES.values():
        for x in t.specs(names):
            f = function_tool(x["spec"]); n += 1
            assert (f["type"], f["name"], f["description"], f["parameters"], f["strict"]) == ("function", x["spec"]["name"], x["spec"]["description"], x["spec"]["input_schema"], False)
            json.dumps(f)
    assert n > 20


def test_several_calls_over_several_steps(ai):
    ran, said = [], []
    tools = [{"spec": SPEC("add", {"a": {"type": "integer"}, "b": {"type": "integer"}}, required=["a", "b"]), "fn": lambda a, b: ran.append((a, b)) or {"sum": a + b}}]
    ai.answers = [resp(think("rs_1"), call("1", "add", {"a": 1, "b": 2}), call("2", "add", {"a": 3, "b": 4})), resp(think("rs_2"), call("3", "add", {"a": 3, "b": 7})), resp(text("Ten."))]
    r = go(tools, progress=lambda p, m: said.append((p, m)))
    assert r["text"] == "Ten." and ran == [(1, 2), (3, 4), (3, 7)] and r["rounds"] == 2 and r["usage"]["input"] == 300
    a, b, z = (q["input"] for q in ai.requests)
    assert b[:len(a)] == a and z[:len(b)] == b                                                    # history only grows
    assert [i["type"] for i in b[1:]] == ["reasoning", "function_call", "function_call", "function_call_output", "function_call_output"]
    assert b[1]["encrypted_content"] == "sealed-rs_1" and [i["call_id"] for i in b[4:]] == ["call_1", "call_2"] and b[4]["output"] == '{"sum":3}'
    assert all(q["tools"] == ai.requests[0]["tools"] for q in ai.requests)
    assert any("Step 3" in m for _, m in said) and [p for p, _ in said] == sorted(p for p, _ in said)


def test_tool_errors_go_back_to_the_model(ai):
    def boom(): raise RuntimeError("private detail")
    def no(n): raise ValueError("That channel does not exist.")
    tools = [{"spec": SPEC("boom"), "fn": boom}, {"spec": SPEC("no", {"n": {"type": "integer"}}, required=["n"]), "fn": no}]
    ai.answers = [resp(call("1", "boom"), call("2", "no", {"n": 1}), call("3", "ghost"), call("4", "no", raw="{oops"), call("5", "no", {"n": "x"}), call("6", "no"), call("7", "no", raw="[1]")), resp(text("Sorry."))]
    r = go(tools)
    out = [i["output"] for i in ai.requests[1]["input"] if i.get("type") == "function_call_output"]
    assert len(out) == 7 and all(o.startswith("Error: ") for o in out) and not any(t["ok"] for t in r["trace"])
    assert "private detail" not in out[0] and "does not exist" in out[1] and "no tool named ghost" in out[2] and "not valid JSON" in out[3] and "type integer" in out[4] and "needs 'n'" in out[5] and "JSON object" in out[6]


@pytest.mark.parametrize("limit", ["LLM_MAX_TOOL_ROUNDS", "LLM_MAX_TOOL_CALLS"])
def test_limits_stop_a_loop(ai, monkeypatch, limit):
    monkeypatch.setattr(settings, limit, 3); ran = []
    ai.answers = [resp(call("1", "x"))]
    with pytest.raises(core.AgentError) as e:
        go([{"spec": SPEC("x"), "fn": lambda: ran.append(1)}])
    assert e.value.kind == "limit" and len(ran) == 3 and len(ai.requests) == 4 and len(e.value.meta["trace"]) == 3 and e.value.meta["usage"]["input"] == 400


# ---------------------------------------------------------------- failures. In each, no tool may run
def test_unfinished_answers_run_no_tools(ai):
    e = failure(ai, resp(call("1", "x"), status="incomplete", why="max_output_tokens")); assert e.kind == B.CUT_OFF and e.meta["usage"]["output"] == 20
    assert failure(ai, resp(status="incomplete", why="content_filter")).kind == B.REFUSED
    assert failure(ai, resp(call("1", "x"), status="incomplete", why="max_messages")).kind == B.UNFINISHED


def test_refusal(ai):
    assert failure(ai, resp(refusal(), call("1", "x"))).kind == B.REFUSED


def test_rate_limit_is_retried_then_reported(ai):
    ai.answers = [fail(429, "rate_limit_exceeded"), resp(text("Back."))]; assert go()["text"] == "Back."
    ai.requests.clear(); assert failure(ai, fail(429, "rate_limit_exceeded")).kind == B.RATE and len(ai.requests) == settings.LLM_MAX_RETRIES + 1
    assert failure(ai, fail(429, "insufficient_quota")).kind == B.QUOTA


def test_failure_inside_a_response(ai, monkeypatch):
    monkeypatch.setattr("backend.agents.providers.openai.time.sleep", lambda s: None)
    bad = resp(status="failed", error={"code": "server_error", "message": "x"})
    ai.answers = [bad, resp(text("Back."))]; assert go()["text"] == "Back."
    assert failure(ai, bad).kind == B.SERVER


def test_timeout(ai, monkeypatch):
    monkeypatch.setattr(settings, "LLM_TIMEOUT_SECONDS", 0.3); monkeypatch.setattr(settings, "LLM_MAX_RETRIES", 1)
    e = failure(ai, slow); assert e.kind == B.TIMEOUT and "LLM_TIMEOUT_SECONDS" in str(e) and len(ai.requests) == 2


@pytest.mark.parametrize("answer,kind,word", [
    (fail(404, "model_not_found"), B.MODEL, "OPENAI_MODEL"), (fail(400, "model_not_found"), B.MODEL, "OPENAI_MODEL"), (fail(401, "invalid_api_key"), B.AUTH, "OPENAI_API_KEY"),
    (fail(400, "unsupported_value", param="reasoning.effort"), B.BAD_REQUEST, "OPENAI_REASONING_EFFORT"), (fail(400, "context_length_exceeded"), B.TOO_LONG, "too long"), (fail(500), B.SERVER, "not available")])
def test_api_errors(ai, caplog, answer, kind, word):
    with caplog.at_level(logging.DEBUG):
        e = failure(ai, answer)
    assert e.kind == kind and word in str(e) and KEY not in caplog.text


def test_no_connection(ai, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1"); ai.answers = [resp(text("x"))]
    with pytest.raises(core.AgentError) as e:
        go()
    assert e.value.kind == B.CONNECTION


# ---------------------------------------------------------------- through the app: agent, approval, history, restore
def ask(c, w, **k): return wait(c, w, c.post(f"/api/workflows/{w}/agent", json={"stage": "features", **k}))
def latest(c, w): return next(p for p in get(c, w)["proposals"] if p["stage"] == "features")


def test_agent_proposes_and_a_person_decides(ai, c, w):
    path = lambda ch: f"features/stages/hcp/channels/{ch}/transform"
    tr = lambda a: {"alpha": a, "window": 3, "delay": 0, "saturation": "power", "params": {"p": 0.5}, "scale": "typical"}
    ch = lambda n, to, p=None: {"path": p or path(n), "label": f"Change {n}", "to": to, "reason": f"Because of {n}", "evidence": "R2 0.5"}
    now = lambda: {x["name"]: x["transform"] for x in get(c, w)["config"]["features"]["stages"]["hcp"]["channels"]}
    if "model" not in get(c, w)["status"]:                                                     # when this file runs on its own
        assert wait(c, w, c.post(f"/api/workflows/{w}/runs", json={"name": "Mine", "recipe": get(c, w, "/recipe")["recipe"]}))["status"] == "done"
        assert c.post(f"/api/workflows/{w}/runs/{get(c, w, '/runs')[0]['id']}/final", json={"reason": "Test"}).status_code == 200
    for st in ("review", "features"):
        assert c.post(f"/api/workflows/{w}/approve/{st}", json={"approve": True}).status_code == 200
    c.post(f"/api/workflows/{w}/versions", json={"name": "Before the agent"})
    was, rev = now(), get(c, w)["rev"]
    ai.answers = [resp(think(), call("1", "get_context"), call("2", "propose_changes", {"summary": "s", "changes": [ch("calls", 5, path("calls") + "/alpha")]})),        # 5 is out of range: refused by the app
                  resp(call("3", "propose_changes", {"summary": "Three", "changes": [ch("calls", tr(0.7)), ch("samples", json.dumps(tr(0.6))), ch("speaker", tr(0.2))]})), resp(text("Three suggestions."))]
    q = ask(c, w, message="Tune adstock"); assert q["status"] == "done", q
    m = get(c, w, "/messages?stage=features")[-1]["meta"]; assert m["engine"] == "openai" and [t["ok"] for t in m["trace"]] == [True, False, True] and m["model"] and m["seconds"] >= 0
    p = latest(c, w); assert p["engine"] == "openai" and [i["status"] for i in p["items"]] == ["open"] * 3 and isinstance(p["items"][1]["to"], dict)
    assert now() == was and get(c, w)["rev"] == rev                                            # nothing moved
    i, j, k = p["items"]; url = f"/api/workflows/{w}/proposals/{p['id']}"
    assert i["from"] == was["calls"] and i["to"] == tr(0.7) and i["reason"]
    assert c.post(url, json={"decisions": {i["id"]: {"action": "accept", "value": {**tr(0.7), "alpha": 9}}}}).status_code == 422 and now() == was
    assert c.post(url, json={"decisions": {i["id"]: {"action": "accept"}, j["id"]: {"action": "accept", "value": tr(0.5)}, k["id"]: {"action": "reject", "reason": "No"}}}).status_code == 200
    assert now()["calls"] == tr(0.7) and now()["samples"] == tr(0.5) and now()["speaker"] == was["speaker"]
    with Session() as db:
        done = db.get(Proposal, p["id"]); assert not done.open and [x["status"] for x in done.items] == ["accepted", "edited", "rejected"]
        assert done.items[1]["suggested"] == tr(0.6)                                               # an edit keeps what the agent first said
    log = get(c, w, "/log")[:3]
    assert all(x["actor"] == "Ana" and x["at"] for x in log) and any("OpenAI agent, edited" in x["reason"] for x in log) and any(x["action"].startswith("Rejected") for x in log)
    assert any(d for x in log for d in x["changes"])
    assert get(c, w)["status"]["model"]["state"] == "stale" and get(c, w)["status"]["features"]["state"] != "approved"
    v = next(v for v in get(c, w, "/versions") if v["name"] == "Before the agent")
    assert c.post(f"/api/workflows/{w}/versions/{v['id']}/restore").status_code == 200 and now() == was


def test_provider_failure_is_shown_and_rules_still_work(ai, c, w):
    ai.answers = [fail(429, "insufficient_quota")]
    q = ask(c, w); assert q["status"] == "failed" and "credit" in q["error"]
    m = get(c, w, "/messages?stage=features")[-1]; assert m["meta"]["failed"] and m["meta"]["kind"] == "quota" and "credit" in m["text"]
    s = c.get("/api/ai/status").json(); assert s["state"] == "unavailable" and "credit" in s["problem"]
    n = len(ai.requests); assert ask(c, w, use_rules=True)["status"] == "done" and len(ai.requests) == n
    assert get(c, w, "/messages?stage=features")[-1]["meta"]["engine"] == "rules"


def test_without_a_key_rules_run_and_say_so(ai, c, w, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    assert c.get("/api/ai/status").json()["state"] == "not_configured" and not c.get("/api/meta").json()["ai"]["on"]
    assert ask(c, w)["status"] == "done" and get(c, w, "/messages?stage=features")[-1]["meta"]["engine"] == "rules" and not ai.requests
    r = c.post(f"/api/workflows/{w}/agent", json={"stage": "features", "message": "Why?"}); assert r.status_code == 422 and "OPENAI_API_KEY" in r.text


def test_key_never_reaches_the_browser(ai, c, w):
    ai.answers = [resp(text("Fine."))]; ask(c, w)
    assert KEY not in "".join(c.get(u).text for u in ("/api/meta", "/api/ai/status", f"/api/workflows/{w}", f"/api/workflows/{w}/messages?stage=features", f"/api/workflows/{w}/log"))
    c.cookies.clear(); assert c.get("/api/ai/status").status_code == 401
