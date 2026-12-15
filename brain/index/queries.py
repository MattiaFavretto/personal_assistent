"""Small read/write helpers used by later stages."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone


def status_counts(conn: sqlite3.Connection, depth: int = 2) -> dict[str, dict[str, int]]:
    """Pending work per topic: {topic: {new, changed, deleted}}.

    Topics are truncated to ``depth`` path components (0 = full topic).
    """
    out: dict[str, dict[str, int]] = {}
    for r in conn.execute(
        "SELECT topic, status, COUNT(*) n FROM files WHERE status IN ('new','changed','deleted')"
        " GROUP BY topic, status"
    ):
        t = "/".join(r["topic"].split("/")[:depth]) if depth else r["topic"]
        out.setdefault(t, {"new": 0, "changed": 0, "deleted": 0})[r["status"]] += r["n"]
    return dict(sorted(out.items()))


def set_short_description(conn: sqlite3.Connection, file_id: int, description: str) -> None:
    """Update description in files and FTS, keeping the extracted text."""
    row = conn.execute("SELECT text FROM files_fts WHERE rowid=?", (file_id,)).fetchone()
    path = conn.execute("SELECT source, rel_path FROM files WHERE id=?", (file_id,)).fetchone()
    conn.execute("UPDATE files SET short_description=? WHERE id=?", (description, file_id))
    conn.execute("DELETE FROM files_fts WHERE rowid=?", (file_id,))
    conn.execute("INSERT INTO files_fts(rowid, path, short_description, text) VALUES (?,?,?,?)",
                 (file_id, f"{path['source']}/{path['rel_path']}", description, row["text"] if row else ""))
    conn.commit()


def update_file_fts_text(conn: sqlite3.Connection, file_id: int, text: str, max_chars: int) -> None:
    """Update extracted/transcribed text in FTS, keeping path and short_description."""
    row = conn.execute("SELECT source, rel_path, short_description FROM files WHERE id=?", (file_id,)).fetchone()
    if row is None:
        return
    conn.execute("DELETE FROM files_fts WHERE rowid=?", (file_id,))
    conn.execute(
        "INSERT INTO files_fts(rowid, path, short_description, text) VALUES (?,?,?,?)",
        (file_id, f"{row['source']}/{row['rel_path']}", row["short_description"] or "", text[:max_chars]),
    )
    conn.commit()


def mark_ok(conn: sqlite3.Connection, file_id: int) -> None:
    """Mark a new/changed file as processed downstream."""
    conn.execute("UPDATE files SET status='ok', indexed_at=? WHERE id=? AND status IN ('new','changed')",
                 (datetime.now(timezone.utc).isoformat(timespec="seconds"), file_id))
    conn.commit()
