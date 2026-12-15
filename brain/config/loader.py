"""Load and validate brain.config.yaml."""
from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import ValidationError

from .schema import BrainConfig

CONFIG_ENV = "BRAIN_CONFIG"
DEFAULT_CONFIG_NAME = "brain.config.yaml"


class ConfigError(Exception):
    pass


def resolve_config_path(path: str | Path | None = None) -> Path:
    """Explicit path > $BRAIN_CONFIG > ./brain.config.yaml."""
    if path:
        return Path(path).expanduser()
    env = os.environ.get(CONFIG_ENV)
    return Path(env).expanduser() if env else Path.cwd() / DEFAULT_CONFIG_NAME


def load_config(path: str | Path | None = None) -> BrainConfig:
    p = resolve_config_path(path)
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {p}: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{p}: top level must be a mapping")
    try:
        return BrainConfig.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"invalid config {p}:\n{e}") from e
