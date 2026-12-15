"""Host-side context shared by all helpers: config, DB, path policy, bounding."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from brain.config.schema import BrainConfig
from brain.fs.storage import LocalStorage, Storage
from brain.fs.topics import TopicResolver


class PathNotAllowed(PermissionError):
    pass


def window(text: str, start: int, max_chars: int) -> str:
    """Return text[start:start+max_chars] plus a truncation marker when cut."""
    start = max(0, int(start))
    if start > len(text):
        return f"[start={start} is beyond the end of the text (length {len(text)})]"
    end = start + max_chars
    out = text[start:end]
    if end < len(text):
        out += f"\n[... truncated {len(text) - end} chars, use start={end} ]"
    return out


def read_window(path: Path, start: int, max_chars: int, count_cap: int = 5_000_000) -> str:
    """Bounded streaming read of a text file (char offsets, UTF-8, errors replaced)."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        skipped = 0
        while skipped < start:
            chunk = f.read(min(65536, start - skipped))
            if not chunk:
                break
            skipped += len(chunk)
        if skipped < start:
            return f"[start={start} is beyond the end of the file (length {skipped})]"
        text = f.read(max_chars)
        remaining = 0
        while chunk := f.read(65536):
            remaining += len(chunk)
            if remaining > count_cap:
                break
    if remaining:
        plus = "+" if remaining > count_cap else ""
        text += f"\n[... truncated {remaining}{plus} chars, use start={start + len(text)} ]"
    return text


class HelperContext:
    def __init__(
        self,
        cfg: BrainConfig,
        conn: sqlite3.Connection,
        storage: Storage | None = None,
        *,
        session_id: int | None = None,
        approval_broker=None,
        default_topic: str | None = None,
    ):
        from .repos import RepoRegistry  # local import: repos depends on context

        self.cfg = cfg
        self.conn = conn
        self.storage = storage or LocalStorage()
        self.resolver = TopicResolver(cfg, self.storage)
        self.repos = RepoRegistry(self)
        self.session_id: int | None = session_id
        self.default_topic: str | None = default_topic
        self._approval_broker = approval_broker
        self.confirmed_repos: set[tuple[int | None, str]] = set()

    @property
    def approval_broker(self):
        if self._approval_broker is None:
            from brain.writes.approvals import ApprovalBroker

            self._approval_broker = ApprovalBroker(
                self.conn, timeout_s=self.cfg.writes.approval_timeout_s
            )
        return self._approval_broker

    @approval_broker.setter
    def approval_broker(self, broker) -> None:
        self._approval_broker = broker

    # ---- bounds ------------------------------------------------------------
    def cap(self, n: int, default: int = 8000) -> int:
        try:
            n = int(n)
        except (TypeError, ValueError):
            n = default
        return max(1, min(n, self.cfg.helpers.max_chars_cap))

    # ---- paths -------------------------------------------------------------
    @property
    def root(self) -> Path:
        return Path(os.path.realpath(self.cfg.drive_root))

    def resolve_path(self, p: str) -> Path:
        """Resolve a model-supplied path; it must be inside drive_root (symlinks
        resolved) and not inside a .git directory."""
        raw = str(p).strip()
        if not raw or "\0" in raw:
            raise ValueError("empty or invalid path")
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = self.cfg.drive_root / path
        real = Path(os.path.realpath(path))
        root = self.root
        if real != root and root not in real.parents:
            raise PathNotAllowed(f"path outside the allowed roots: {p}")
        if ".git" in real.relative_to(root).parts:
            raise PathNotAllowed(f"access to .git directories is not allowed: {p}")
        return real

    def display(self, real: Path) -> str:
        rel = real.relative_to(self.root)
        return rel.as_posix() if rel.parts else "."

    def locate(self, real: Path) -> tuple[str | None, str]:
        """(source, source-relative path) for paths inside a source; else (None, root-relative)."""
        parts = real.relative_to(self.root).parts
        if parts and parts[0] in self.cfg.sources:
            return parts[0], "/".join(parts[1:])
        return None, "/".join(parts)

    def file_row(self, real: Path) -> sqlite3.Row | None:
        source, rel = self.locate(real)
        if source is None:
            return None
        return self.conn.execute(
            "SELECT * FROM files WHERE source=? AND rel_path=? AND status!='deleted'", (source, rel)
        ).fetchone()

    def transcript_path(self, source: str, rel: str) -> Path:
        """_brain/transcripts/<source>/<rel with .md suffix> (tablet/ for tablet PDFs)."""
        return self.cfg.service_dir / "transcripts" / source / Path(rel).with_suffix(".md")  # type: ignore[operator]

    def allowed_read_roots(self) -> list[str]:
        """Roots the sandboxed process may read directly (drive mirror + local repos)."""
        roots = [str(self.root)]
        for _topic, spec in self.repos.all():
            if spec.use_local and spec.local_path:
                roots.append(str(spec.local_path.expanduser()))
        return roots
