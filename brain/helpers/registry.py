"""Helper registry: one plain function per helper, first parameter is the host context.

The registry feeds (a) the dispatcher used by the sandbox RPC, (b) the stubs the
sandboxed code imports as ``brain_api``, (c) the compact prompt reference.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Helper:
    name: str
    fn: Callable
    group: str       # "read" | "write"
    signature: str   # compact, without the ctx parameter, e.g. "(query, topic=None, k=10)"
    returns: str     # return annotation text, may be empty
    doc: str         # full docstring
    summary: str     # first docstring line


REGISTRY: dict[str, Helper] = {}


def _compact_signature(fn: Callable) -> str:
    params = list(inspect.signature(fn).parameters.values())[1:]  # drop ctx
    parts = [p.name if p.default is inspect.Parameter.empty else f"{p.name}={p.default!r}" for p in params]
    return "(" + ", ".join(parts) + ")"


def helper(group: str = "read") -> Callable[[Callable], Callable]:
    def deco(fn: Callable) -> Callable:
        doc = inspect.getdoc(fn) or ""
        REGISTRY[fn.__name__] = Helper(
            name=fn.__name__, fn=fn, group=group, signature=_compact_signature(fn),
            returns=str(fn.__annotations__.get("return", "")), doc=doc,
            summary=doc.splitlines()[0] if doc else "",
        )
        return fn
    return deco


def call(ctx: Any, name: str, args: list | tuple = (), kwargs: dict | None = None) -> Any:
    h = REGISTRY.get(name)
    if h is None:
        raise ValueError(f"unknown helper {name!r}")
    return h.fn(ctx, *args, **(kwargs or {}))


def resolve_allowed_helpers(
    allowed: list[str] | tuple[str, ...] | str | None = None,
    *,
    include_writes: bool = False,
) -> set[str]:
    """Resolve an allowed_helpers spec ('read' | 'all' | 'none' | list[str]) to helper names."""
    if allowed is None:
        return {h.name for h in REGISTRY.values() if include_writes or h.group != "write"}
    if allowed == "all":
        return set(REGISTRY)
    if allowed == "read":
        return {h.name for h in REGISTRY.values() if h.group != "write"}
    if allowed == "none":
        return set()
    if isinstance(allowed, str):
        raise ValueError(f"unknown allowed_helpers mode: {allowed!r}")
    names = set(allowed)
    unknown = names - set(REGISTRY)
    if unknown:
        raise ValueError(f"unknown helper(s) in allowed_helpers: {sorted(unknown)}")
    return names


def manifest(
    allowed: list[str] | tuple[str, ...] | str | None = None,
    include_writes: bool = True,
) -> list[dict]:
    """Serializable description of helpers (sent to the sandbox)."""
    names = resolve_allowed_helpers(allowed, include_writes=include_writes)
    return [
        {"name": h.name, "signature": h.signature, "doc": h.doc}
        for h in REGISTRY.values()
        if h.name in names
    ]


HEADER = (
    "Python helpers, pre-imported (also `from brain_api import *`). All reads are bounded and read-only.\n"
    "Paths are \"<source>/<category>/...\" (e.g. obsidian/scuola/ml/a.md); topics are \"<category>/...\" "
    "(e.g. scuola/ml). Use print(); stdout is cut at ~6000 chars.\n"
    "Bounded output ends with \"[... truncated N chars, use start=X ]\": pass start=X to continue."
)


def reference(
    include_writes: bool = False,
    allowed: list[str] | tuple[str, ...] | str | None = None,
) -> str:
    """Compact one-line-per-function reference for the system prompt."""
    names = resolve_allowed_helpers(allowed, include_writes=include_writes)
    lines = [HEADER]
    for h in REGISTRY.values():
        if h.name not in names:
            continue
        ret = f" -> {h.returns}" if h.returns else ""
        lines.append(f"{h.name}{h.signature}{ret}: {h.summary}")
    return "\n".join(lines)


def estimate_tokens(text: str) -> int:
    """Rough token estimate (about 4 characters per token)."""
    return -(-len(text) // 4)
