"""FTS5 query layer."""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass


@dataclass
class SearchHit:
    file_id: int
    source: str
    rel_path: str
    topic: str
    kind: str
    snippet: str
    score: float  # bm25: lower is better


def build_match(query: str, mode: str = "all") -> str | None:
    """Turn free text into a safe FTS5 query (prefix match per word)."""
    tokens = re.findall(r"\w+", query, re.UNICODE)
    if not tokens:
        return None
    return (" OR " if mode == "any" else " ").join(f'"{t}"*' for t in tokens)


def search(conn: sqlite3.Connection, query: str, topic: str | None = None,
           source: str | None = None, kind: str | None = None, limit: int = 10,
           mode: str = "all") -> list[SearchHit]:
    match = build_match(query, mode)
    if match is None:
        return []
    sql = [
        "SELECT f.id, f.source, f.rel_path, f.topic, f.kind, f.short_description,",
        "  snippet(files_fts, 2, '[', ']', '…', 12) AS snip,",
        "  bm25(files_fts, 3.0, 2.0, 1.0) AS score",
        "FROM files_fts JOIN files f ON f.id = files_fts.rowid",
        "WHERE files_fts MATCH ? AND f.status != 'deleted'",
    ]
    args: list = [match]
    if topic:
        t = topic.strip("/")
        like = t.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "/%"
        sql.append("AND (f.topic = ? OR f.topic LIKE ? ESCAPE '\\')")
        args += [t, like]
    if source:
        sql.append("AND f.source = ?"); args.append(source)
    if kind:
        sql.append("AND f.kind = ?"); args.append(kind)
    sql.append("ORDER BY score LIMIT ?")
    args.append(limit)
    return [
        SearchHit(r["id"], r["source"], r["rel_path"], r["topic"], r["kind"],
                  (r["snip"] or r["short_description"] or "").replace("\n", " "), r["score"])
        for r in conn.execute("\n".join(sql), args)
    ]
