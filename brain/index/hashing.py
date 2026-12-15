"""Stable hashes for files and folders."""
from __future__ import annotations

import hashlib
from pathlib import Path

from brain.fs.storage import Storage


def sha256_file(path: Path, storage: Storage, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with storage.open_binary(path) as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def folder_hash(files: list[tuple[str, str]], folders: list[tuple[str, str]]) -> str:
    """Hash of direct children: (file name, file sha) and (subfolder name, its hash).

    Order-independent and prefix-safe (type tag + tab separators).
    """
    lines = sorted([f"f\t{n}\t{h}" for n, h in files] + [f"d\t{n}\t{h}" for n, h in folders])
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
