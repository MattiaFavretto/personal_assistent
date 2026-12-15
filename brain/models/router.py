"""Roles -> profiles -> adapters, with capability checks and per-call logging."""
from __future__ import annotations

import logging
import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from brain.config.schema import BrainConfig, ProfileConfig
from brain.observability import scrub_text

from .adapters import AnthropicAdapter, FakeAdapter, OpenAIAdapter, OpenAICompatAdapter
from .cli_adapter import AntigravityCLIAdapter
from .types import (AdapterError, Completion, Image, Message, ModelAdapter, ModelCapabilityError, Usage,
                    messages_tokens)

log = logging.getLogger("brain.models")

VISION_ROLES = frozenset({"ocr"})


def create_adapter(p: ProfileConfig) -> ModelAdapter:
    """Build an adapter from a profile. The only place that knows adapter names."""
    api_kw = dict(api_key_env=p.api_key_env, stream=p.stream, vision=p.vision)
    if p.timeout_s:
        api_kw["timeout_s"] = p.timeout_s
    if p.base_url:
        api_kw["base_url"] = p.base_url
    if p.adapter == "anthropic":
        return AnthropicAdapter(**api_kw)
    if p.adapter == "openai":
        return OpenAIAdapter(**api_kw)
    if p.adapter == "openai_compat":
        return OpenAICompatAdapter(**api_kw)
    if p.adapter == "antigravity_cli":
        return AntigravityCLIAdapter(command=p.command or "agy", timeout_s=p.timeout_s or 300.0,
                                     output_format=p.output_format, extra_args=p.extra_args,
                                     prompt_via=p.prompt_via)
    if p.adapter == "fake":
        return FakeAdapter(p.script or [], vision=p.vision is not False)
    raise ValueError(f"unknown adapter {p.adapter!r}")


@dataclass
class ResolvedModel:
    role: str
    profile_name: str
    profile: ProfileConfig
    adapter: ModelAdapter

    @property
    def supports_vision(self) -> bool:
        return "vision" in self.adapter.capabilities


def estimate_cost(p: ProfileConfig, u: Usage) -> float | None:
    if p.price is None:
        return None
    cached = min(u.cached_tokens, u.input_tokens)
    cached_price = p.price.cached if p.price.cached is not None else p.price.input
    return ((u.input_tokens - cached) * p.price.input + cached * cached_price
            + u.output_tokens * p.price.output) / 1_000_000


class ModelRouter:
    def __init__(self, cfg: BrainConfig, conn: sqlite3.Connection | None = None,
                 adapter_factory: Callable[[ProfileConfig], ModelAdapter] = create_adapter,
                 *, debug: bool = False):
        self.cfg, self.conn, self._factory = cfg, conn, adapter_factory
        self.debug = debug
        self._adapters: dict[str, ModelAdapter] = {}

    # ---- resolution ---------------------------------------------------------
    def adapter_for(self, profile_name: str) -> ModelAdapter:
        if profile_name not in self._adapters:
            self._adapters[profile_name] = self._factory(self._profile(profile_name))
        return self._adapters[profile_name]

    def register_adapter(self, profile_name: str, adapter: ModelAdapter) -> None:
        self._adapters[profile_name] = adapter

    def _profile(self, name: str) -> ProfileConfig:
        try:
            return self.cfg.models.profiles[name]
        except KeyError:
            known = ", ".join(self.cfg.models.profiles) or "none"
            raise ValueError(f"unknown model profile {name!r} (configured: {known})") from None

    def resolve(self, role: str, *, profile: str | None = None, role_overrides: dict[str, str] | None = None,
                needs_vision: bool = False) -> ResolvedModel:
        """Precedence: ``profile`` (per-chat override) > ``role_overrides`` (action) > config roles."""
        name = profile or (role_overrides or {}).get(role) or self.cfg.models.roles.get(role)
        if not name:
            raise ValueError(f"role {role!r} has no profile: set models.roles.{role} in the config")
        prof = self._profile(name)
        res = ResolvedModel(role, name, prof, self.adapter_for(name))
        if (needs_vision or role in VISION_ROLES) and not res.supports_vision:
            raise ModelCapabilityError(
                f"role '{role}' needs a vision-capable model, but profile '{name}' "
                f"(adapter {prof.adapter}) does not support images. Choose another profile for this role, "
                f"or set `vision: true` on the profile if the model can read images.")
        return res

    # ---- calling ------------------------------------------------------------
    def complete(self, role: str, messages: list[Message], *, images: list[Image] | None = None,
                 profile: str | None = None, role_overrides: dict[str, str] | None = None,
                 max_tokens: int | None = None, temperature: float | None = None,
                 session_id: int | None = None, on_text: Callable[[str], None] | None = None) -> Completion:
        res = self.resolve(role, profile=profile, role_overrides=role_overrides, needs_vision=bool(images))
        p = res.profile
        ctx_tokens = messages_tokens(messages)
        if self.debug or self.cfg.debug or os.environ.get("BRAIN_DEBUG", "").strip() in ("1", "true", "yes"):
            rendered = "\n".join(f"[{m.role}] {m.content}" for m in messages)
            log.debug("debug prompt role=%s profile=%s model=%s:\n%s",
                      res.role, res.profile_name, res.profile.model, scrub_text(rendered, self.cfg))
        t0 = time.monotonic()
        try:
            comp = res.adapter.complete(
                messages, model=p.model, max_tokens=max_tokens or p.max_tokens,
                temperature=temperature if temperature is not None else p.temperature,
                images=images, on_text=on_text)
        except Exception as e:
            self._log(res, ctx_tokens, None, (time.monotonic() - t0), str(e)[:500], session_id)
            raise
        self._log(res, ctx_tokens, comp.usage, time.monotonic() - t0, None, session_id)
        return comp

    def _log(self, res: ResolvedModel, ctx_tokens: int, u: Usage | None, secs: float,
             error: str | None, session_id: int | None) -> None:
        cost = estimate_cost(res.profile, u) if u else None
        log.info("model call role=%s profile=%s model=%s context~%d tokens in=%s out=%s cached=%s "
                 "cost=%s %dms%s", res.role, res.profile_name, res.profile.model, ctx_tokens,
                 u.input_tokens if u else "-", u.output_tokens if u else "-", u.cached_tokens if u else "-",
                 f"${cost:.5f}" if cost is not None else "n/a", secs * 1000,
                 f" ERROR: {error}" if error else "")
        if self.conn is None:
            return
        self.conn.execute(
            "INSERT INTO model_calls(ts, role, profile, adapter, model, input_tokens, output_tokens,"
            " cached_tokens, context_tokens_est, cost_usd, duration_ms, ok, error, session_id)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), res.role, res.profile_name,
             res.profile.adapter, res.profile.model, u.input_tokens if u else None,
             u.output_tokens if u else None, u.cached_tokens if u else None, ctx_tokens, cost,
             int(secs * 1000), 0 if error else 1, error, session_id))
        self.conn.commit()
