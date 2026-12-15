"""Glue: run a model-written snippet against a HelperContext."""
from __future__ import annotations

from brain.config.schema import BrainConfig
from brain.helpers import HelperContext, call, manifest, resolve_allowed_helpers

from .base import Sandbox, SandboxResult
from .docker_sandbox import DockerSandbox
from .subprocess_sandbox import SubprocessSandbox


def make_sandbox(cfg: BrainConfig, kind: str | None = None) -> Sandbox:
    kind = kind or cfg.sandbox.kind
    if kind == "docker":
        return DockerSandbox(cfg.sandbox)
    if kind == "subprocess":
        return SubprocessSandbox(cfg.sandbox)
    raise ValueError(f"unknown sandbox kind {kind!r}")


def run_snippet(
    ctx: HelperContext,
    code: str,
    sandbox: Sandbox | None = None,
    *,
    allowed_helpers: list[str] | tuple[str, ...] | str | None = None,
) -> SandboxResult:
    sandbox = sandbox or make_sandbox(ctx.cfg)
    allowed_set = resolve_allowed_helpers(allowed_helpers, include_writes=True)

    def _dispatch(name: str, args: list, kwargs: dict):
        if name not in allowed_set:
            raise PermissionError(f"helper {name!r} is not allowed in this action")
        return call(ctx, name, args, kwargs)

    return sandbox.run(
        code,
        dispatch=_dispatch,
        manifest=manifest(allowed=allowed_helpers, include_writes=True),
        allow_read=ctx.allowed_read_roots(),
    )
