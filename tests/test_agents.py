"""The agent loop and tools through the optional Anthropic adapter, driven by a scripted stand-in for the API."""
from types import SimpleNamespace as NS
import pytest
from backend.agents import core, definitions
from backend.agents.providers.anthropic import AnthropicProvider
from backend.agents.tools import Tools
from backend import workflow as W
from backend.db import Brand, Session, Workflow, init
from backend import settings


def msg(stop, *blocks):
    return NS(stop_reason=stop, content=list(blocks), usage=NS(input_tokens=10, output_tokens=5, cache_creation_input_tokens=0, cache_read_input_tokens=3))
T = lambda t: NS(type="text", text=t)
U = lambda i, n, **k: NS(type="tool_use", id=i, name=n, input=k)


class Fake:
    def __init__(self, *r): self.r, self.calls = list(r), []; self.beta = NS(messages=self)
    def create(self, **k): self.calls.append({**k, "messages": list(k["messages"])}); return self.r.pop(0)


@pytest.fixture(scope="module")
def sw():
    init()
    with Session() as s:
        b = Brand(name="Agents"); s.add(b); s.flush()
        w = Workflow(name="W", brand_id=b.id, config=W.blank_config(), status={}); s.add(w); s.flush()
        for p in sorted(settings.DEMO_DIR.glob("*.csv")):
            W.add_file(s, w, p.name, p.read_bytes(), "t")
        W.build_datasets(s, w, "t"); s.commit()
        yield s, w


def test_loop_tools_and_errors(sw):
    s, w = sw
    t = Tools(s, w, "features", "Ana"); names = definitions.STAGES["features"][1]
    tr = {"alpha": 0.6, "window": 2, "delay": 0, "saturation": "power", "params": {"p": 0.5}, "scale": "typical"}
    ch = lambda path, to: {"path": path, "label": "x", "to": to, "reason": "r", "evidence": "e"}
    good, bad = "features/stages/hcp/channels/calls/transform", "features/stages/hcp/channels/nothing/transform/alpha"
    f = Fake(msg("tool_use", T("Looking."), U("1", "get_context"), U("2", "nope")), msg("tool_use", U("3", "propose_changes", summary="s", changes=[ch(good, tr), ch(bad, 1)])),
             msg("tool_use", U("4", "propose_changes", summary="s", changes=[ch(good, tr)])), msg("end_turn", T("All set.")))
    before = W.get_path(w.config, good)
    r = core.run("sys", t.specs(names), [], "go", provider=AnthropicProvider(f))
    assert r["text"] == "All set." and [x["ok"] for x in r["trace"]] == [True, False, False, True]
    assert W.get_path(w.config, good) == before and len(t.items) == 1 and t.items[0]["from"] == before      # nothing changes until a person accepts
    last = f.calls[-1]["messages"]
    assert len(last[2]["content"]) == 2 and last[2]["content"][1]["is_error"]                                # all results go back in one message
    assert all(f.calls[i + 1]["messages"][:len(f.calls[i]["messages"])] == f.calls[i]["messages"] for i in range(3))   # history only grows


def test_stops(sw):
    for stop in ("max_tokens", "refusal", "schema_enforcement_failed"):
        ran = []
        with pytest.raises(core.AgentError):
            core.run("s", [{"spec": {"name": "x"}, "fn": lambda: ran.append(1)}], [], "go", provider=AnthropicProvider(Fake(msg(stop, U("1", "x")))))
        assert not ran


def test_every_stage_has_its_tools(sw):
    s, w = sw
    for st, (_, names, _) in definitions.STAGES.items():
        for x in Tools(s, w, st, "a").specs(names):
            assert callable(x["fn"]) and x["spec"]["input_schema"]["type"] == "object"


def test_model_agent_tools(sw):
    s, w = sw
    t = Tools(s, w, "model", "Ana")
    r = t.fit_models([{"name": "A", "why": "w", "family": "ols"}, {"name": "B", "why": "w", "family": "ridge", "drop_channels": ["samples"], "transforms": {"calls": {"alpha": 0.6}}}, {"name": "C", "why": "w", "family": "ols", "drop_channels": ["zzz"]}])
    assert [x["status"] for x in r] == ["done", "done", "failed"]
    assert "samples" not in [x["channel"] for x in r[1]["summary"]["rows"]]
    t.propose_changes("s", [{"path": "final_run", "label": "Use A", "to": "A", "reason": "r"}])
    W.apply_items(s, w, "model", t.items, "Ana", True)
    assert t.get_results()["model"] == "A" and t.budget_scenario(optimise_total=None, plan={"calls": 1000000.0})["rows"]
    assert t.deep_dive("hcp", "specialty", False)["rows"]


def test_people_are_not_sent(sw):
    s, w = sw
    t = Tools(s, w, "data", "Ana")
    assert "values" not in t.preview_file("npi_calls", "npi_id")
    calls = W.read_blob(next(f for f in W.files(s, w) if f.name == "npi_calls").blob)
    assert all("values" not in t.preview_file("npi_calls", c) for c in ("hcp_id", "crm_account_id", "call_id", "territory"))
    npi = calls["npi_id"].iloc[0]
    assert npi not in str(t.list_files()) + str(t.dataset_summary()) + str(t.data_checks())
