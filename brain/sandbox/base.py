"""Shared sandbox types."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Protocol, Sequence

Dispatch = Callable[[str, list, dict], Any]


@dataclass
class SandboxResult:
    ok: bool
    stdout: str = ""
    stderr: str = ""
    truncated: bool = False
    duration_ms: int = 0
    error_type: str | None = None
    error: str | None = None  # short message of the failure, if any
    violations: list[str] = field(default_factory=list)  # blocked operations attempted

    def to_dict(self) -> dict:
        return asdict(self)


class Sandbox(Protocol):
    def run(self, code: str, *, dispatch: Dispatch, manifest: list[dict],
            allow_read: Sequence[str] = ()) -> SandboxResult: ...
