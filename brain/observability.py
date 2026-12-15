"""Structured logging, secret scrubbing, and debug prompt tracing."""
from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Iterable

from brain.credentials import get_secret, scrub

_DEFAULT_SECRET_ENVS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GITHUB_TOKEN")


def collect_secret_values(cfg=None, extra_envs: Iterable[str] = ()) -> list[str]:
    """Collect configured secret values from env/keyring for log scrubbing (never logs the values)."""
    envs: set[str] = set(_DEFAULT_SECRET_ENVS) | set(extra_envs)
    if cfg is not None:
        gh_env = getattr(getattr(cfg, "helpers", None), "github_token_env", None)
        if gh_env:
            envs.add(gh_env)
        profiles = getattr(getattr(cfg, "models", None), "profiles", {}) or {}
        for p in profiles.values():
            k = getattr(p, "api_key_env", None)
            if k:
                envs.add(k)
    vals: list[str] = []
    for name in envs:
        val = get_secret(name)
        if val:
            vals.append(val)
    return vals


def scrub_text(text: str, cfg=None, extra_secrets: Iterable[str] = ()) -> str:
    secrets = collect_secret_values(cfg) + [s for s in extra_secrets if s]
    return scrub(text, secrets)


class StructuredFormatter(logging.Formatter):
    """Structured logger (key=value or JSON) that scrubs secret values automatically."""

    def __init__(self, *, json_format: bool = False, cfg=None):
        super().__init__()
        self.json_format = json_format
        self.cfg = cfg

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="seconds")
        msg = scrub_text(record.getMessage(), self.cfg)
        if self.json_format:
            payload = {
                "ts": ts,
                "level": record.levelname,
                "logger": record.name,
                "message": msg,
            }
            if record.exc_info:
                payload["exc"] = scrub_text(self.formatException(record.exc_info), self.cfg)
            return json.dumps(payload, ensure_ascii=False)
        line = f"ts={ts} level={record.levelname} logger={record.name} msg={msg!r}"
        if record.exc_info:
            line += "\n" + scrub_text(self.formatException(record.exc_info), self.cfg)
        return line


def configure_logging(
    *,
    debug: bool = False,
    json_logs: bool = False,
    stream=None,
    cfg=None,
) -> logging.Logger:
    """Configure the root `brain` logger with structured output and optional debug prompt tracing."""
    is_debug = debug or os.environ.get("BRAIN_DEBUG", "").strip() in ("1", "true", "yes")
    root = logging.getLogger("brain")
    root.setLevel(logging.DEBUG if is_debug else logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setLevel(logging.DEBUG if is_debug else logging.INFO)
    handler.setFormatter(StructuredFormatter(json_format=json_logs, cfg=cfg))
    root.addHandler(handler)
    root.propagate = False
    return root
