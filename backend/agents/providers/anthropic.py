"""Anthropic through the Messages API. Optional: pip install -r requirements-anthropic.txt, then LLM_PROVIDER=anthropic."""
from __future__ import annotations

import importlib.util
import logging
import os

from ... import settings
from . import base as B

log = logging.getLogger("beacon.agents")


class AnthropicProvider(B.Provider):
    name, label = "anthropic", "Claude"

    def __init__(self, client=None):
        self.model, self.effort = settings.ANTHROPIC_MODEL, settings.ANTHROPIC_EFFORT
        self._client = client

    def problem(self) -> str:
        if self._client:
            return ""
        if not importlib.util.find_spec("anthropic"):
            return "The Anthropic package is not installed. Run pip install -r requirements-anthropic.txt."
        return "" if os.getenv("ANTHROPIC_API_KEY", "").strip() else "ANTHROPIC_API_KEY is not set on the server."

    def client(self):
        if not self._client:
            import anthropic
            self._client = anthropic.Anthropic(max_retries=settings.LLM_MAX_RETRIES, timeout=settings.LLM_TIMEOUT_SECONDS)
        return self._client

    def check(self):
        import anthropic
        try:
            self.client().with_options(timeout=10, max_retries=0).models.retrieve(self.model)
            return True
        except anthropic.PermissionDeniedError:
            return False
        except anthropic.AnthropicError as e:
            raise self.classify(e, 10) from None

    def classify(self, e, seconds=None) -> B.ProviderError:
        import anthropic
        if isinstance(e, anthropic.APITimeoutError):
            return B.ProviderError(B.TIMEOUT, f"Claude did not answer within {seconds or settings.LLM_TIMEOUT_SECONDS} seconds. Try again.")
        if isinstance(e, anthropic.APIConnectionError):
            return B.ProviderError(B.CONNECTION, "The server could not reach Claude. Check its network access to api.anthropic.com.")
        log.error("anthropic %s status=%s %s", type(e).__name__, getattr(e, "status_code", None), "" if isinstance(e, anthropic.AuthenticationError) else B.redact(e))
        if isinstance(e, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
            return B.ProviderError(B.AUTH, "Claude refused the sign-in. Check ANTHROPIC_API_KEY on the server.")
        if isinstance(e, anthropic.NotFoundError):
            return B.ProviderError(B.MODEL, f"The model '{self.model}' is not available to this key. Set ANTHROPIC_MODEL.")
        if isinstance(e, anthropic.RateLimitError):
            return B.ProviderError(B.RATE, "Claude is rate limited right now. Try again in a minute.")
        if isinstance(e, anthropic.BadRequestError):
            return B.ProviderError(B.BAD_REQUEST, "Claude rejected the request. The details are in the server log.")
        return B.ProviderError(B.SERVER, "Claude is not available right now. Try again shortly.")

    def start(self, system, tools, history, message):
        return _Conversation(self, system, tools, history, message)


class _Conversation(B.Conversation):
    def __init__(self, provider, system, tools, history, message):
        self.p, self.system, self.tools = provider, system, tools
        self.msgs: list = [*history, {"role": "user", "content": message}]

    def add_results(self, results):
        self.msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": r.call.id, "content": r.content, **({"is_error": True} if r.failed else {})} for r in results]})

    def ask(self):
        import anthropic
        try:
            r = self.p.client().beta.messages.create(
                model=self.p.model, max_tokens=min(settings.LLM_MAX_OUTPUT_TOKENS, 16000), system=self.system, tools=self.tools, messages=list(self.msgs), cache_control={"type": "ephemeral"},
                output_config={"effort": self.p.effort}, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        except anthropic.AnthropicError as e:
            raise self.p.classify(e) from None
        u = getattr(r, "usage", None)
        cached = (getattr(u, "cache_read_input_tokens", 0) or 0) if u else 0
        usage = B.Usage((u.input_tokens or 0) + (getattr(u, "cache_creation_input_tokens", 0) or 0) + cached, cached, u.output_tokens or 0) if u else B.Usage()
        if r.stop_reason not in ("end_turn", "stop_sequence", "tool_use", "pause_turn"):
            kind, text = {"max_tokens": (B.CUT_OFF, "The answer was cut off because it ran too long. Ask for a smaller step."),
                          "refusal": (B.REFUSED, "The model declined this request. Rephrase it and try again.")}.get(r.stop_reason, (B.UNFINISHED, "The model stopped before finishing. Try again."))
            e = B.ProviderError(kind, text); e.usage = usage
            raise e
        self.msgs.append({"role": "assistant", "content": r.content})        # unchanged: later turns must see the same history
        calls = [B.ToolCall(b.id, b.name, b.input if isinstance(b.input, dict) else None, "" if isinstance(b.input, dict) else "The arguments must be a JSON object.")
                 for b in r.content if b.type == "tool_use"] if r.stop_reason == "tool_use" else []
        return B.Turn("\n\n".join(b.text for b in r.content if b.type == "text").strip(), calls, usage, getattr(r, "model", self.p.model), getattr(r, "id", ""), r.stop_reason != "pause_turn")
