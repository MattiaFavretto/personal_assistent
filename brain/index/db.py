"""SQLite connection helper (the DB lives outside Drive, see config.db_path)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .migrations import migrate


def connect(path: str | Path, *, check_same_thread: bool = False) -> sqlite3.Connection:
    """Open (creating if needed) and migrate the database. Use ':memory:' in tests."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if str(path) != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
    try:
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp._fts_probe USING fts5(x)")
        conn.execute("DROP TABLE temp._fts_probe")
    except sqlite3.OperationalError as e:
        raise RuntimeError("this SQLite build lacks FTS5") from e
    migrate(conn)
    return conn


open_db = connect
