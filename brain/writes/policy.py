"""Path safety, size checks, and allowed-location enforcement for host writes."""
from __future__ import annotations

import difflib
import hashlib
import os
from pathlib import Path, PurePosixPath

from brain.config.schema import BrainConfig
from brain.helpers.context import HelperContext, PathNotAllowed


def check_content_size(cfg: BrainConfig, content: str) -> bytes:
    """Encode UTF-8 and enforce writes.max_file_bytes."""
    data = content.encode("utf-8")
    limit = cfg.writes.max_file_bytes
    if len(data) > limit:
        raise ValueError(f"content exceeds max_file_bytes ({len(data)} > {limit})")
    return data


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unified_diff(old_text: str, new_text: str, label: str) -> str:
    lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{label}",
        tofile=f"b/{label}",
    )
    return "".join(lines)


def _check_raw_parts(raw_path: str) -> Path:
    raw = str(raw_path).strip()
    if not raw or "\0" in raw:
        raise ValueError("empty or invalid path")
    p = Path(raw).expanduser()
    parts = PurePosixPath(raw.replace("\\", "/")).parts
    if ".." in parts:
        raise PathNotAllowed(f"path traversal ('..') is not allowed: {raw_path}")
    if ".git" in parts:
        raise PathNotAllowed(f"writes inside .git are not allowed: {raw_path}")
    return p


def _is_within(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def _has_symlink_escape(path: Path, allowed_roots: list[Path]) -> bool:
    """Ensure no symlink along ``path`` resolves outside ``allowed_roots``."""
    real = Path(os.path.realpath(path))
    if not any(_is_within(real, r) and real != r for r in allowed_roots):
        return True
    if ".git" in real.parts:
        return True
    return False


def allowed_create_roots(ctx: HelperContext) -> list[Path]:
    """Roots where new file creation is permitted: _brain, local repos, config writes.allowed_dirs."""
    roots: list[Path] = []
    if ctx.cfg.service_dir is not None:
        roots.append(Path(os.path.realpath(ctx.cfg.service_dir)))
    for _topic, spec in ctx.repos.all():
        if spec.use_local and spec.local_path is not None:
            roots.append(Path(os.path.realpath(spec.local_path.expanduser())))
    for d in ctx.cfg.writes.allowed_dirs:
        roots.append(Path(os.path.realpath(d)))
    return roots


def allowed_modify_roots(ctx: HelperContext) -> list[Path]:
    """Roots where propose_edit / propose_delete may operate (with approval)."""
    roots = [ctx.root]
    if ctx.cfg.service_dir is not None:
        roots.append(Path(os.path.realpath(ctx.cfg.service_dir)))
    for d in ctx.cfg.writes.allowed_dirs:
        roots.append(Path(os.path.realpath(d)))
    return roots


def resolve_create_path(ctx: HelperContext, raw_path: str) -> tuple[Path, str]:
    """Resolve and validate a target path for ``create_file``.

    Returns (real_target_path, display_path). Raises PathNotAllowed / FileExistsError.
    """
    p = _check_raw_parts(raw_path)
    if not p.is_absolute():
        p = ctx.cfg.drive_root / p
    roots = allowed_create_roots(ctx)
    # Check symlink escape on parent and final target
    real_target = Path(os.path.realpath(p))
    if _has_symlink_escape(real_target, roots):
        raise PathNotAllowed(
            f"create_file path is outside allowed locations (_brain, local repos, writes.allowed_dirs): {raw_path}"
        )
    if p.is_symlink() or real_target.exists():
        raise FileExistsError(f"file already exists: {raw_path}; use propose_edit to modify existing files")
    try:
        display = real_target.relative_to(ctx.root).as_posix()
    except ValueError:
        display = str(real_target)
    return real_target, display


def resolve_modify_path(ctx: HelperContext, raw_path: str) -> tuple[Path, str]:
    """Resolve and validate an existing non-repo file for ``propose_edit`` / ``propose_delete``."""
    p = _check_raw_parts(raw_path)
    if not p.is_absolute():
        p = ctx.cfg.drive_root / p
    roots = allowed_modify_roots(ctx)
    real_target = Path(os.path.realpath(p))
    if _has_symlink_escape(real_target, roots):
        raise PathNotAllowed(f"path outside allowed workspace roots: {raw_path}")
    if not real_target.is_file():
        raise FileNotFoundError(f"file not found: {raw_path}")
    try:
        display = real_target.relative_to(ctx.root).as_posix()
    except ValueError:
        display = str(real_target)
    return real_target, display


def resolve_repo_write_path(repo_root: Path, raw_path: str) -> tuple[Path, str]:
    """Resolve and validate a path inside a local git repo for ``repo_edit``."""
    norm = str(raw_path).replace("\\", "/").strip().lstrip("/")
    parts = PurePosixPath(norm).parts
    if not norm or "\0" in norm or ".." in parts or ".git" in parts:
        raise PathNotAllowed(f"path not allowed in repository: {raw_path!r}")
    repo_real = Path(os.path.realpath(repo_root))
    candidate = repo_root / norm
    if candidate.is_symlink():
        raise PathNotAllowed(f"refusing to write through symlink: {raw_path!r}")
    real_target = Path(os.path.realpath(candidate))
    if not (_is_within(real_target, repo_real) and real_target != repo_real):
        raise PathNotAllowed(f"path escapes repository root: {raw_path!r}")
    if ".git" in real_target.relative_to(repo_real).parts:
        raise PathNotAllowed(f"writes inside .git are not allowed: {raw_path!r}")
    return real_target, norm
