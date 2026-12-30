"""What the agent loop needs from a language model, in terms that belong to no vendor."""
from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

# Why a call failed. The loop and the screens rely on these, never on a vendor's own error classes.
AUTH, MODEL, RATE, QUOTA, TOO_LONG, BAD_REQUEST, CONNECTION, TIMEOUT, SERVER, CUT_OFF, REFUSED, UNFINISHED = (
    "auth", "model", "rate_limit", "quota", "context_too_long", "bad_request", "connection", "timeout", "server", "cut_off", "refused", "unfinished")


class ProviderError(Exception):
    """kind is one of the values above. The message is safe to show: it never holds a key or raw vendor text."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict | None              # None when the model sent something that is not a JSON object
    error: str = ""


@dataclass
class ToolResult:
    call: ToolCall
    content: str
    failed: bool = False


@dataclass
class Usage:
    input: int = 0                      # all input tokens, including cached ones
    cached: int = 0
    output: int = 0                     # all output tokens, including reasoning
    reasoning: int = 0

    def __iadd__(self, o: "Usage"):
        self.input += o.input; self.cached += o.cached; self.output += o.output; self.reasoning += o.reasoning
        return self


@dataclass
class Turn:
    """One complete answer from the model. With calls, the loop runs them and asks again. With neither calls nor done, it asks again."""
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    request_id: str = ""
    done: bool = True


class Conversation(ABC):
    """One agent run. It holds the history in the vendor's own format, because reasoning must go back unchanged."""

    @abstractmethod
    def ask(self) -> Turn:
        """Send everything so far. Raises ProviderError when there is no complete, usable answer."""

    @abstractmethod
    def add_results(self, results: list[ToolResult]) -> None:
        """Queue the result of every call in the last turn."""


class Provider(ABC):
    name = ""                           # value of LLM_PROVIDER
    label = ""                          # shown to people
    model = ""

    @abstractmethod
    def problem(self) -> str:
        """Why this provider cannot be used, in words for an administrator. Empty when it is ready."""

    @abstractmethod
    def check(self) -> bool:
        """Contact the vendor without generating anything. True: key and model work. False: cannot tell. Raises ProviderError when they do not."""

    @abstractmethod
    def start(self, system: str, tools: list[dict], history: list[dict], message: str) -> Conversation:
        """tools: [{name, description, input_schema}]. history: [{role: user|assistant, content: text}]."""


def redact(text) -> str:
    """For the server log only: remove anything that looks like a key."""
    t = str(text)
    for k, v in os.environ.items():
        if v and len(v) >= 8 and k.endswith(("_API_KEY", "_TOKEN", "_SECRET")):
            t = t.replace(v, "[key]")
    return re.sub(r"\b(sk|key)-[\w*.\-]{4,}", "[key]", t)[:600]
