"""Provider-neutral types for the model layer."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol

Role = Literal["system", "user", "assistant"]


@dataclass
class Message:
    role: Role
    content: str
    # Marks the end of a stable prefix: adapters that support prompt caching put a
    # cache breakpoint after this message (others ignore it).
    cache: bool = False


@dataclass
class Image:
    media_type: str  # e.g. image/png
    data: bytes


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0     # input tokens served from the prompt cache
    estimated: bool = False    # True when the provider gave no counts (e.g. CLI)


@dataclass
class Completion:
    text: str
    usage: Usage = field(default_factory=Usage)
    raw: Any = None
    stop_reason: str | None = None


class AdapterError(RuntimeError):
    """Any failure talking to a model (HTTP, CLI, bad response). Never contains secrets."""


class ModelCapabilityError(AdapterError):
    """The selected profile cannot do what the role/call needs (e.g. no vision)."""


class ModelAdapter(Protocol):
    capabilities: frozenset[str]  # subset of {"vision", "caching", "streaming"}

    def complete(self, messages: list[Message], *, model: str, max_tokens: int,
                 temperature: float | None = None, images: list[Image] | None = None,
                 on_text: Callable[[str], None] | None = None) -> Completion: ...


def estimate_tokens(text: str) -> int:
    """Rough token estimate (about 4 characters per token)."""
    return -(-len(text) // 4)


def messages_tokens(messages: list[Message]) -> int:
    return sum(estimate_tokens(m.content) + 4 for m in messages)
