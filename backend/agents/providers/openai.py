"""OpenAI through the Responses API, with native function calling."""
from __future__ import annotations

import json
import logging
import os
import time

from ... import settings
from . import base as B

log = logging.getLogger("beacon.agents")
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")      # which ones work depends on the model


class OpenAIProvider(B.Provider):
    name, label = "openai", "OpenAI"

    def __init__(self, client=None):
        self.model, self.effort = settings.OPENAI_MODEL, settings.OPENAI_REASONING_EFFORT
        self._client = client

    def problem(self) -> str:
        if not self._client and not os.getenv("OPENAI_API_KEY", "").strip():
            return "OPENAI_API_KEY is not set on the server."
        if self.effort not in (*EFFORTS, "off"):
            return f"OPENAI_REASONING_EFFORT must be one of {', '.join(EFFORTS)}, or off."
        return ""

    def client(self):
        if not self._client:
            import openai
            self._client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"].strip(), timeout=settings.LLM_TIMEOUT_SECONDS, max_retries=settings.LLM_MAX_RETRIES)
        return self._client

    def check(self):
        import openai
        try:
            self.client().with_options(timeout=10, max_retries=0).models.retrieve(self.model)
            return True
        except openai.PermissionDeniedError:            # a restricted key may be allowed to run models but not to look them up
            return False
        except openai.OpenAIError as e:
            raise self.classify(e, 10) from None

    def classify(self, e, seconds=None) -> B.ProviderError:
        import openai
        if isinstance(e, openai.APITimeoutError):
            return B.ProviderError(B.TIMEOUT, f"OpenAI did not answer within {seconds or settings.LLM_TIMEOUT_SECONDS} seconds. Try again" + ("." if seconds else ", or raise LLM_TIMEOUT_SECONDS."))
        if isinstance(e, openai.APIConnectionError):
            return B.ProviderError(B.CONNECTION, "The server could not reach OpenAI. Check its network access to api.openai.com.")
        if not isinstance(e, openai.APIStatusError):
            log.error("openai %s", type(e).__name__)
            return B.ProviderError(B.SERVER, "OpenAI sent an answer that could not be read. Try again.")
        status, code, param = e.status_code, e.code or "", e.param or ""
        log.error("openai status=%s code=%s param=%s request=%s %s", status, code, param, e.request_id, "" if status == 401 else B.redact(e.message))
        if status in (401, 403):
            return B.ProviderError(B.AUTH, "OpenAI refused the sign-in. Check OPENAI_API_KEY on the server, and that its project may use this model.")
        if status == 404 or code == "model_not_found":
            return B.ProviderError(B.MODEL, f"The model '{self.model}' is not available to this key. Set OPENAI_MODEL.")
        if code in ("insufficient_quota", "billing_hard_limit_reached"):
            return B.ProviderError(B.QUOTA, "The OpenAI account has no credit left. Add credit or raise its limit, then try again.")
        if status == 429:
            return B.ProviderError(B.RATE, "OpenAI is rate limiting this account right now. Try again in a minute.")
        if code == "context_length_exceeded":
            return B.ProviderError(B.TOO_LONG, "The conversation is too long for the model. Ask for a smaller step.")
        if param.startswith("reasoning"):
            return B.ProviderError(B.BAD_REQUEST, f"The model '{self.model}' does not accept the reasoning effort '{self.effort}'. Change OPENAI_REASONING_EFFORT.")
        if status >= 500:
            return B.ProviderError(B.SERVER, "OpenAI is not available right now. Try again shortly.")
        return B.ProviderError(B.BAD_REQUEST, "OpenAI rejected the request. The details are in the server log.")

    def start(self, system, tools, history, message):
        return _Conversation(self, system, tools, history, message)


def function_tool(spec: dict) -> dict:
    """Same name, description and JSON schema. Strict mode is off because some settings are open-ended objects,
    which strict mode does not allow. The loop checks every call against the schema instead."""
    return {"type": "function", "name": spec["name"], "description": spec["description"], "parameters": spec["input_schema"], "strict": False}


class _Conversation(B.Conversation):
    def __init__(self, provider, system, tools, history, message):
        self.p, self.system = provider, system
        self.tools = [function_tool(t) for t in tools]
        self.items: list = [*({"role": m["role"], "content": m["content"]} for m in history), {"role": "user", "content": message}]

    def add_results(self, results):
        self.items += [{"type": "function_call_output", "call_id": r.call.id, "output": ("Error: " if r.failed else "") + r.content} for r in results]

    def ask(self):
        # store=False: OpenAI keeps no copy for later retrieval, so the encrypted reasoning travels with the history
        args = {"model": self.p.model, "instructions": self.system, "input": list(self.items), "tools": self.tools, "parallel_tool_calls": True,
                "max_output_tokens": settings.LLM_MAX_OUTPUT_TOKENS, "store": False}
        if self.p.effort != "off":
            args |= {"reasoning": {"effort": self.p.effort}, "include": ["reasoning.encrypted_content"]}
        for attempt in range(settings.LLM_MAX_RETRIES + 1):
            r = self._create(args)
            code = getattr(getattr(r, "error", None), "code", None)
            if r.status != "failed" or code not in ("server_error", "rate_limit_exceeded") or attempt == settings.LLM_MAX_RETRIES:
                break
            time.sleep(min(2 ** attempt, 8))        # the SDK retries HTTP errors, but not a failure reported inside a response
        return self._read(r)

    def _create(self, args):
        import openai
        try:
            return self.p.client().responses.create(**args)
        except openai.OpenAIError as e:
            raise self.p.classify(e) from None

    def _read(self, r):
        u = r.usage
        usage = B.Usage(u.input_tokens, getattr(u.input_tokens_details, "cached_tokens", 0) or 0, u.output_tokens, getattr(u.output_tokens_details, "reasoning_tokens", 0) or 0) if u else B.Usage()
        if r.status != "completed":                 # calls in a partial answer may be cut short, so none of them run
            e = self._stopped(r); e.usage = usage
            raise e
        for t in getattr(r, "input_transformations", None) or []:
            log.warning("openai left out earlier reasoning: %s", getattr(t, "reason", "unknown"))
        said, notes, calls = [], [], []
        for o in r.output:
            if o.type == "message":
                for c in o.content:
                    if c.type == "refusal":
                        e = B.ProviderError(B.REFUSED, "The model declined this request. Rephrase it and try again."); e.usage = usage
                        raise e
                    if c.type == "output_text":
                        (notes if getattr(o, "phase", None) == "commentary" else said).append(c.text)
            elif o.type == "function_call":
                calls.append(_call(o))
        self.items += r.output                       # unchanged and in order, reasoning included
        return B.Turn("\n\n".join(said or notes).strip(), calls, usage, r.model, r.id)

    def _stopped(self, r):
        why = getattr(r.incomplete_details, "reason", None) if r.status == "incomplete" else getattr(r.error, "code", None)
        log.error("openai response=%s status=%s reason=%s", r.id, r.status, why)
        if why == "max_output_tokens":
            return B.ProviderError(B.CUT_OFF, "The answer was cut off because it ran too long. Ask for a smaller step, or raise LLM_MAX_OUTPUT_TOKENS.")
        if why in ("content_filter", "invalid_prompt", "bio_policy", "misalignment_policy_violation"):
            return B.ProviderError(B.REFUSED, "OpenAI's safety checks stopped this request. Rephrase it and try again.")
        if why == "rate_limit_exceeded":
            return B.ProviderError(B.RATE, "OpenAI is rate limiting this account right now. Try again in a minute.")
        if r.status == "failed":
            return B.ProviderError(B.SERVER, "OpenAI is not available right now. Try again shortly.")
        return B.ProviderError(B.UNFINISHED, "The model stopped before finishing. Try again.")


def _call(o) -> B.ToolCall:
    try:
        a = json.loads(o.arguments or "{}")
        if isinstance(a, dict):
            return B.ToolCall(o.call_id, o.name, a)
        err = "The arguments must be a JSON object."
    except json.JSONDecodeError as e:
        err = f"The arguments are not valid JSON: {e.msg}."
    return B.ToolCall(o.call_id, o.name, None, err)
