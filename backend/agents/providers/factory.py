"""Choose the provider named by LLM_PROVIDER."""
from __future__ import annotations

import time

from ... import settings
from .anthropic import AnthropicProvider
from .base import AUTH, CONNECTION, MODEL, QUOTA, RATE, SERVER, TIMEOUT, Provider, ProviderError
from .gemini import GeminiProvider
from .openai import OpenAIProvider

PROVIDERS: dict[str, type[Provider]] = {p.name: p for p in (OpenAIProvider, AnthropicProvider, GeminiProvider)}
LABELS = {**{n: p.label for n, p in PROVIDERS.items()}, "claude": "Claude"}


def get_provider() -> Provider:
    if settings.LLM_PROVIDER not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER is '{settings.LLM_PROVIDER}'. Use one of: {', '.join(PROVIDERS)}.")
    return PROVIDERS[settings.LLM_PROVIDER]()


DOWN = {AUTH, CONNECTION, MODEL, QUOTA, RATE, SERVER, TIMEOUT}
_seen: dict = {"until": 0.0, "state": "configured", "problem": ""}


def remember(state: str, problem: str = "", seconds: int = 300):
    _seen.update(until=time.monotonic() + seconds, state=state, problem=problem)


def note_run(kind: str = "", problem: str = ""):
    if not kind:
        remember("connected")
    elif kind in DOWN:
        remember("unavailable", problem, 60)


def status(check: bool = False) -> dict:
    try:
        p = get_provider()
    except ValueError as e:
        return {"on": False, "state": "not_configured", "provider": None, "label": None, "model": None, "problem": str(e)}
    out = {"on": False, "state": "off", "provider": p.name, "label": p.label, "model": p.model, "problem": "The agents are switched off on the server (BEACON_AGENTS=off)."}
    if not settings.AGENTS_ON:
        return out
    if p.problem():
        return {**out, "state": "not_configured", "problem": p.problem()}
    if check and time.monotonic() > _seen["until"]:
        try:
            remember("connected" if p.check() else "configured")
        except ProviderError as e:
            remember("unavailable", str(e), 60)
    return {**out, "on": True, "state": _seen["state"], "problem": _seen["problem"]}
