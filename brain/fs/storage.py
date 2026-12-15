"""Thin storage abstraction over the filesystem (swappable later)."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol


def atomic_write_text(path: Path, content: str) -> None:
    """Write ``content`` to a sibling temp file, fsync, and atomically rename into ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class Entry:
    name: str
    path: Path
    is_dir: bool
    is_file: bool


@dataclass(frozen=True)
class FileStat:
    size: int
    mtime_ns: int


class Storage(Protocol):
    def exists(self, path: Path) -> bool: ...
    def is_dir(self, path: Path) -> bool: ...
    def is_file(self, path: Path) -> bool: ...
    def list_dirs(self, path: Path) -> list[Path]: ...
    def list_files(self, path: Path) -> list[Path]: ...
    def iter_dir(self, path: Path) -> list[Entry]: ...
    def stat(self, path: Path) -> FileStat: ...
    def open_binary(self, path: Path) -> BinaryIO: ...
    def read_text(self, path: Path) -> str: ...
    def write_text(self, path: Path, content: str) -> None: ...


class LocalStorage:
    def exists(self, path: Path) -> bool:
        return path.exists()

    def is_dir(self, path: Path) -> bool:
        return path.is_dir()

    def is_file(self, path: Path) -> bool:
        return path.is_file()

    def list_dirs(self, path: Path) -> list[Path]:
        if not path.is_dir():
            return []
        return sorted(p for p in path.iterdir() if p.is_dir())

    def list_files(self, path: Path) -> list[Path]:
        if not path.is_dir():
            return []
        return sorted(p for p in path.iterdir() if p.is_file())

    def read_text(self, path: Path) -> str:
        return path.read_text(encoding="utf-8")

    def write_text(self, path: Path, content: str) -> None:
        atomic_write_text(path, content)

    def iter_dir(self, path: Path) -> list[Entry]:
        """Entries of a directory (symlinked dirs are reported as files=False, dirs=False)."""
        out = []
        with os.scandir(path) as it:
            for e in it:
                is_link = e.is_symlink()
                out.append(Entry(
                    e.name, Path(e.path),
                    is_dir=e.is_dir(follow_symlinks=False),
                    is_file=e.is_file(follow_symlinks=True) and not (is_link and e.is_dir()),
                ))
        return sorted(out, key=lambda x: x.name)

    def stat(self, path: Path) -> FileStat:
        st = path.stat()
        return FileStat(size=st.st_size, mtime_ns=st.st_mtime_ns)

    def open_binary(self, path: Path) -> BinaryIO:
        return path.open("rb")
