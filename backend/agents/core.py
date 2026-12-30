"""The agent loop: ask the model, run the tools it calls in this server, return the results, repeat.
Nothing here depends on which provider is used. The model only ever sees what a tool returns."""
from __future__ import annotations

import json
import logging
import time

from .. import settings
from .providers.base import Provider, ProviderError, ToolResult, Usage
from .providers.factory import get_provider

log = logging.getLogger("beacon.agents")
MAX_RESULT = 60000


class AgentError(ValueError):
    """Shown to the person. meta records what had happened by then."""

    def __init__(self, message: str, kind: str = "limit", meta: dict | None = None):
        super().__init__(message)
        self.kind, self.meta = kind, meta or {}


def run(system: str, tools: list, history: list[dict], message: str, progress=None, provider: Provider | None = None) -> dict:
    """tools: [{"spec": {name, description, input_schema}, "fn": callable}].
    Returns {text, trace, usage, provider, model, rounds, seconds}. Tool failures go back to the model; provider failures raise AgentError."""
    p = provider or get_provider()
    if p.problem():
        raise AgentError(f"The AI agents are not set up. {p.problem()}", "setup")
    by_name = {t["spec"]["name"]: t for t in tools}
    chat = p.start(system, [t["spec"] for t in tools], history, message)
    trace, usage, t0 = [], Usage(), time.monotonic()
    info = {"model": p.model, "rounds": 0}
    meta = lambda: {"trace": trace, "usage": vars(usage), "provider": p.name, **info, "seconds": round(time.monotonic() - t0, 1)}
    say = progress or (lambda *_: None)
    say(0.05, "Reading the request")
    while True:
        try:
            turn = chat.ask()
        except ProviderError as e:
            usage += getattr(e, "usage", Usage())
            raise AgentError(str(e), e.kind, meta()) from None
        usage += turn.usage
        info["model"] = turn.model or p.model
        if turn.done and not turn.calls:
            return {"text": turn.text or "Done.", **meta()}
        if info["rounds"] >= settings.LLM_MAX_TOOL_ROUNDS or len(trace) + len(turn.calls) > settings.LLM_MAX_TOOL_CALLS:
            log.warning("agent stopped at its limit: rounds=%s calls=%s", info["rounds"], len(trace))
            raise AgentError("The agent took too many steps without finishing, so it was stopped. Ask for a smaller step, or raise LLM_MAX_TOOL_ROUNDS.", "limit", meta())
        info["rounds"] += 1
        out = []
        for c in turn.calls:                    # one at a time: they share a database session
            step = lambda: min(0.1 + 0.8 * info["rounds"] / (info["rounds"] + 5), 0.92)
            say(step(), f"Step {len(trace) + 1}: " + LABEL.get(c.name, c.name.replace("_", " ").capitalize()))
            body, bad = _execute(by_name.get(c.name), c)
            trace.append({"tool": c.name, "input": json.loads(json.dumps(c.arguments or {}, default=str)) if len(str(c.arguments)) < 4000 else {}, "ok": not bad})
            out.append(ToolResult(c, body, bad))
            if bad:
                say(step(), f"Step {len(trace)} failed. {p.label} is correcting it")
        if out:
            chat.add_results(out)               # every call is answered, all together
            if all(not r.failed for r in out):
                say(step(), f"{len(trace)} {'step' if len(trace) == 1 else 'steps'} done. {p.label} is deciding what is next")


def _execute(tool, call) -> tuple[str, bool]:
    try:
        if not tool:
            raise ValueError(f"There is no tool named {call.name}.")
        if call.arguments is None:
            raise ValueError(call.error)
        wrong = mismatch(tool["spec"].get("input_schema") or {}, call.arguments)
        if wrong:
            raise ValueError(f"The arguments do not match the tool: {wrong}")
        res = tool["fn"](**call.arguments)
        body, bad = res if isinstance(res, str) else json.dumps(res, default=_plain, separators=(",", ":")), False
    except (ValueError, KeyError, TypeError) as e:
        body, bad = f"{type(e).__name__}: {e}", True
    except Exception as e:                                           # noqa: BLE001
        log.exception("tool %s", call.name)
        body, bad = f"The tool failed inside the app ({type(e).__name__}).", True
    return (body[:MAX_RESULT] + " ... cut. Ask for less.", bad) if len(body) > MAX_RESULT else (body, bad)


TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int, "number": (int, float)}


def mismatch(schema: dict, v, at: str = "") -> str:
    """First way a value breaks its JSON schema, for the parts of the standard the tools use. Empty when it fits."""
    where = at or "the arguments"
    t = schema.get("type")
    if t in ("integer", "number") and isinstance(v, bool) or t and not isinstance(v, TYPES[t]) and not (t == "integer" and isinstance(v, float) and v.is_integer()):
        return f"{where} must be of type {t}."
    if "enum" in schema and v not in schema["enum"]:
        return f"{where} must be one of {', '.join(map(str, schema['enum']))}."
    if t == "array" and "items" in schema:
        return next((m for i, x in enumerate(v) if (m := mismatch(schema["items"], x, f"{at}[{i}]"))), "")
    if t == "object":
        props = schema.get("properties") or {}
        for k in schema.get("required") or []:
            if k not in v:
                return f"{where} needs '{k}'."
        extra = set(v) - set(props)
        if extra and schema.get("additionalProperties") is False:
            return f"{where} does not take {', '.join(sorted(extra))}."
        return next((m for k, x in v.items() if k in props and (m := mismatch(props[k], x, f"{at}.{k}".strip(".")))), "")
    return ""


LABEL = {"get_context": "Reading the workflow", "list_files": "Looking at the files", "preview_file": "Previewing a file", "dataset_summary": "Checking the datasets", "test_transform": "Testing adstock and saturation",
         "recommend_transforms": "Searching transformations", "fit_models": "Fitting models", "list_models": "Comparing models", "model_detail": "Reading a model", "propose_changes": "Writing recommendations",
         "get_results": "Reading the results", "budget_scenario": "Testing a budget", "deep_dive": "Cutting the results", "data_checks": "Running data checks"}


def _plain(x):
    import numpy as np
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)
