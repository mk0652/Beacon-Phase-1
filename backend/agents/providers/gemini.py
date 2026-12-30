"""Google Gemini through the Google Gen AI SDK, with manual server-side tool execution."""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import time

from ... import settings
from . import base as B

log = logging.getLogger("beacon.agents")


class GeminiProvider(B.Provider):
    name, label = "gemini", "Google Gemini"

    def __init__(self, client=None):
        self.model = settings.GEMINI_MODEL
        self._client = client

    def problem(self) -> str:
        if not self._client and not importlib.util.find_spec("google.genai"):
            return "The Google Gen AI package is not installed. Rebuild the service with requirements.txt."
        if not self._client and not os.getenv("GEMINI_API_KEY", "").strip():
            return "GEMINI_API_KEY is not set on the server."
        return ""

    def client(self):
        if not self._client:
            from google import genai
            from google.genai import types
            self._client = genai.Client(
                api_key=os.environ["GEMINI_API_KEY"].strip(),
                http_options=types.HttpOptions(timeout=settings.LLM_TIMEOUT_SECONDS * 1000),
            )
        return self._client

    def classify(self, e, seconds=None) -> B.ProviderError:
        from google.genai import errors
        status = getattr(e, "code", None) or getattr(e, "status_code", None)
        msg = str(e).lower()
        log.error("gemini error status=%s type=%s detail=%s", status, type(e).__name__, B.redact(e))
        if isinstance(e, TimeoutError) or "timeout" in type(e).__name__.lower():
            return B.ProviderError(B.TIMEOUT, f"Gemini did not answer within {seconds or settings.LLM_TIMEOUT_SECONDS} seconds. Try again.")
        if status in (401, 403) or "api key" in msg or "permission" in msg:
            return B.ProviderError(B.AUTH, "Gemini refused the API key. Check GEMINI_API_KEY and its API access in Google AI Studio.")
        if status == 404 or "not found" in msg:
            return B.ProviderError(B.MODEL, f"The Gemini model '{self.model}' is not available to this key. Set GEMINI_MODEL.")
        if status == 429 or "resource_exhausted" in msg or "quota" in msg:
            return B.ProviderError(B.RATE, "Gemini is rate limiting this project or its free-tier quota has been reached. Try again later or check AI Studio quotas.")
        if status and status >= 500:
            return B.ProviderError(B.SERVER, "Gemini is not available right now. Try again shortly.")
        if isinstance(e, errors.APIError):
            return B.ProviderError(B.BAD_REQUEST, "Gemini rejected the request. Check the model and tool schema; details are in the server log.")
        return B.ProviderError(B.CONNECTION, "The server could not complete its request to Gemini. Try again shortly.")

    def check(self):
        try:
            self.client().models.get(model=self.model)
            return True
        except Exception as e:
            raise self.classify(e, 10) from None

    def start(self, system, tools, history, message):
        return _Conversation(self, system, tools, history, message)


class _Conversation(B.Conversation):
    def __init__(self, provider, system, tools, history, message):
        from google.genai import types
        self.p = provider
        self.types = types
        self._system = system
        # Gemini accepts a narrower OpenAPI subset than Beacon's JSON Schema.
        # Strip unsupported JSON Schema metadata recursively before declaration.
        def gemini_schema(schema):
            if isinstance(schema, list):
                return [gemini_schema(x) for x in schema]
            if not isinstance(schema, dict):
                return schema
            supported = {"type", "nullable", "required", "format", "description",
                         "properties", "items", "enum", "anyOf", "ref", "defs"}
            out = {}
            for k, v in schema.items():
                if k not in supported:
                    continue
                if k in ("properties", "defs") and isinstance(v, dict):
                    # These dictionaries are keyed by user-defined property/definition
                    # names; preserve those names and normalize each child schema.
                    out[k] = {name: gemini_schema(child) for name, child in v.items()}
                else:
                    out[k] = gemini_schema(v)
            return out
        self.tools = [types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name=t["name"],
                description=t["description"],
                parameters_json_schema=gemini_schema(t["input_schema"]),
            ) for t in tools
        ])] if tools else None
        self.contents = []
        for m in history:
            role = "model" if m["role"] == "assistant" else "user"
            self.contents.append(types.Content(role=role, parts=[types.Part.from_text(text=m["content"])]))
        self.contents.append(types.Content(role="user", parts=[types.Part.from_text(text=message)]))
        self._call_number = 0

    def add_results(self, results):
        parts = []
        for r in results:
            payload = {"result": r.content} if not r.failed else {"error": r.content}
            parts.append(self.types.Part.from_function_response(name=r.call.name, response=payload))
        # GenerateContent expects function responses as a user turn.
        self.contents.append(self.types.Content(role="user", parts=parts))

    def ask(self):
        from google.genai import types
        config = types.GenerateContentConfig(
            system_instruction=self._system,
            tools=self.tools,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            max_output_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
        )
        for attempt in range(settings.LLM_MAX_RETRIES + 1):
            try:
                response = self.p.client().models.generate_content(
                    model=self.p.model, contents=self.contents, config=config
                )
                break
            except Exception as e:
                err = self.p.classify(e)
                if err.kind in (B.RATE, B.SERVER, B.CONNECTION, B.TIMEOUT) and attempt < settings.LLM_MAX_RETRIES:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                raise err from None
        usage_meta = getattr(response, "usage_metadata", None)
        usage = B.Usage(
            getattr(usage_meta, "prompt_token_count", 0) or 0,
            0,
            getattr(usage_meta, "candidates_token_count", 0) or 0,
            getattr(usage_meta, "thoughts_token_count", 0) or 0,
        ) if usage_meta else B.Usage()
        candidates = getattr(response, "candidates", None) or []
        if not candidates or not getattr(candidates[0], "content", None):
            raise B.ProviderError(B.UNFINISHED, "Gemini returned no usable answer. Try again.")
        content = candidates[0].content
        self.contents.append(content)
        calls, texts = [], []
        for part in content.parts or []:
            fc = getattr(part, "function_call", None)
            if fc:
                self._call_number += 1
                args = dict(fc.args) if isinstance(fc.args, dict) else None
                calls.append(B.ToolCall(f"gemini-{self._call_number}", fc.name, args,
                                        "" if args is not None else "The arguments must be a JSON object."))
            elif getattr(part, "text", None):
                texts.append(part.text)
        return B.Turn("\n\n".join(texts).strip(), calls, usage, self.p.model, "", not calls)

    @property
    def _system(self):
        return getattr(self, "__system", "")

    @_system.setter
    def _system(self, value):
        self.__system = value
