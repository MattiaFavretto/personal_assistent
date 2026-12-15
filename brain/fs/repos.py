"""repos.yaml pointer files: parsing and validation."""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from .storage import LocalStorage, Storage

REPOS_FILE = "repos.yaml"


class RepoError(Exception):
    pass


class RepoSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    local_path: Path | None = None
    remote: str | None = None
    mode: Literal["local", "remote-read"] = "local"

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("name must not be empty")
        return v

    @model_validator(mode="after")
    def _need_location(self) -> "RepoSpec":
        if self.local_path is None and not self.remote:
            raise ValueError(f"repo {self.name!r}: need local_path and/or remote")
        return self

    @property
    def use_local(self) -> bool:
        """Local if local_path exists; otherwise remote, read-only."""
        return self.local_path is not None and self.local_path.expanduser().is_dir()

    @property
    def read_only(self) -> bool:
        return not self.use_local


def load_repos_file(path: Path, storage: Storage | None = None) -> list[RepoSpec]:
    st = storage or LocalStorage()
    try:
        raw = yaml.safe_load(st.read_text(path)) or {}
    except yaml.YAMLError as e:
        raise RepoError(f"{path}: invalid YAML: {e}") from e
    if not isinstance(raw, dict) or not isinstance(raw.get("repos", []), list):
        raise RepoError(f"{path}: expected a mapping with a 'repos' list")
    repos: list[RepoSpec] = []
    for i, item in enumerate(raw.get("repos") or []):
        try:
            repos.append(RepoSpec.model_validate(item))
        except ValidationError as e:
            raise RepoError(f"{path}: repos[{i}]: {e}") from e
    names = [r.name for r in repos]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise RepoError(f"{path}: duplicate repo names: {sorted(dup)}")
    return repos


def find_repo_files(root: Path, ignore_dirs: list[str] | None = None) -> list[Path]:
    """Find all repos.yaml under root (skipping ignored directory names)."""
    ignore = [i.strip("/") for i in (ignore_dirs or [])]
    found: list[Path] = []
    if not root.is_dir():
        return found
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if not any(fnmatch.fnmatch(d, g) for g in ignore)
        )
        if REPOS_FILE in filenames:
            found.append(Path(dirpath) / REPOS_FILE)
    return found
