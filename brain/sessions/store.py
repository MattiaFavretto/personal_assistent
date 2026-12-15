"""SQLite session store: metadata, model overrides, messages, executed code, lifecycle & totals."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from brain.writes.audit import session_write_report


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _fmt(dt: datetime | None = None) -> str:
    return (dt or utc_now()).astimezone(timezone.utc).isoformat(timespec="seconds")


def _parse_ts(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass
class Session:
    id: int
    title: str | None
    topic: str | None
    action: str
    created_at: str
    updated_at: str | None
    model_overrides: dict = field(default_factory=dict)
    ended_at: str | None = None
    end_reason: str | None = None
    summary_status: str = "pending"
    summary_path: str | None = None

    @property
    def is_active(self) -> bool:
        return self.ended_at is None


@dataclass
class SessionMessage:
    id: int
    session_id: int
    role: str
    content: str
    created_at: str


@dataclass
class ExecutedCode:
    id: int
    session_id: int
    iteration: int
    role: str
    code: str
    ok: bool
    stdout: str
    stderr: str
    error: str | None
    duration_ms: int
    created_at: str


@dataclass
class SessionDetail:
    session: Session
    messages: list[SessionMessage]
    executed_code: list[ExecutedCode]
    created_files: list[dict]
    approvals: list[dict]
    repo_edits: list[dict]
    tokens_in: int
    tokens_out: int
    total_cost_usd: float | None


def _row_to_session(row: sqlite3.Row) -> Session:
    raw_ov = row["model_overrides_json"]
    overrides = json.loads(raw_ov) if raw_ov else {}
    return Session(
        id=row["id"],
        title=row["title"],
        topic=row["topic"],
        action=row["action"],
        model_overrides=overrides,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        ended_at=row["ended_at"],
        end_reason=row["end_reason"],
        summary_status=row["summary_status"] or "pending",
        summary_path=row["summary_path"],
    )


_SESSION_COLS = (
    "id, title, topic, action, model_overrides_json, "
    "created_at, updated_at, ended_at, end_reason, summary_status, summary_path"
)


def create_session(
    conn: sqlite3.Connection,
    *,
    action: str = "ask",
    topic: str | None = None,
    title: str | None = None,
    model_overrides: dict | None = None,
    created_at: str | None = None,
) -> Session:
    """Create a new chat session starting from zero history."""
    now = created_at or _fmt()
    ov_json = json.dumps(model_overrides) if model_overrides else None
    cur = conn.execute(
        "INSERT INTO sessions(title, topic, action, model_overrides_json, created_at, updated_at) "
        "VALUES (?,?,?,?,?,?)",
        (title, topic, action, ov_json, now, now),
    )
    conn.commit()
    return get_session(conn, int(cur.lastrowid))  # type: ignore[arg-type,return-value]


def get_session(conn: sqlite3.Connection, session_id: int) -> Session | None:
    row = conn.execute(
        f"SELECT {_SESSION_COLS} FROM sessions WHERE id=?",
        (session_id,),
    ).fetchone()
    return _row_to_session(row) if row is not None else None


def list_sessions(conn: sqlite3.Connection, limit: int = 50, active_only: bool = False) -> list[Session]:
    where = "WHERE ended_at IS NULL " if active_only else ""
    rows = conn.execute(
        f"SELECT {_SESSION_COLS} FROM sessions {where}"
        "ORDER BY COALESCE(updated_at, created_at) DESC, id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [_row_to_session(r) for r in rows]


def list_stale_sessions(
    conn: sqlite3.Connection,
    timeout_s: float,
    *,
    now: datetime | None = None,
) -> list[Session]:
    """Return active sessions whose last activity is older than ``timeout_s``."""
    cutoff = (now or utc_now()).astimezone(timezone.utc) - timedelta(seconds=timeout_s)
    stale: list[Session] = []
    for s in list_sessions(conn, limit=500, active_only=True):
        last_ts = _parse_ts(s.updated_at or s.created_at)
        if last_ts <= cutoff:
            stale.append(s)
    return stale


def set_session_action(conn: sqlite3.Connection, session_id: int, action: str) -> None:
    conn.execute(
        "UPDATE sessions SET action=?, updated_at=? WHERE id=?",
        (action, _fmt(), session_id),
    )
    conn.commit()


def append_message(
    conn: sqlite3.Connection,
    session_id: int,
    role: str,
    content: str,
    *,
    created_at: str | None = None,
) -> int:
    now = created_at or _fmt()
    cur = conn.execute(
        "INSERT INTO messages(session_id, role, content, created_at) VALUES (?,?,?,?)",
        (session_id, role, content, now),
    )
    conn.execute("UPDATE sessions SET updated_at=? WHERE id=?", (now, session_id))
    conn.commit()
    return int(cur.lastrowid)  # type: ignore[arg-type]


def get_messages(conn: sqlite3.Connection, session_id: int) -> list[SessionMessage]:
    rows = conn.execute(
        "SELECT id, session_id, role, content, created_at FROM messages "
        "WHERE session_id=? ORDER BY id",
        (session_id,),
    ).fetchall()
    return [
        SessionMessage(r["id"], r["session_id"], r["role"], r["content"], r["created_at"])
        for r in rows
    ]


def record_executed_code(
    conn: sqlite3.Connection,
    session_id: int,
    *,
    iteration: int,
    role: str,
    code: str,
    ok: bool,
    stdout: str = "",
    stderr: str = "",
    error: str | None = None,
    duration_ms: int = 0,
    created_at: str | None = None,
) -> int | None:
    """Persist one executed sandbox snippet for ``session_id`` (if session exists)."""
    if conn.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone() is None:
        return None
    now = created_at or _fmt()
    cur = conn.execute(
        "INSERT INTO session_code(session_id, iteration, role, code, ok, stdout, stderr, error, duration_ms, created_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        (session_id, iteration, role, code, 1 if ok else 0, stdout, stderr, error, duration_ms, now),
    )
    conn.execute("UPDATE sessions SET updated_at=? WHERE id=?", (now, session_id))
    conn.commit()
    return int(cur.lastrowid)  # type: ignore[arg-type]


def get_executed_code(conn: sqlite3.Connection, session_id: int) -> list[ExecutedCode]:
    rows = conn.execute(
        "SELECT id, session_id, iteration, role, code, ok, stdout, stderr, error, duration_ms, created_at "
        "FROM session_code WHERE session_id=? ORDER BY id",
        (session_id,),
    ).fetchall()
    return [
        ExecutedCode(
            id=r["id"],
            session_id=r["session_id"],
            iteration=r["iteration"],
            role=r["role"],
            code=r["code"],
            ok=bool(r["ok"]),
            stdout=r["stdout"] or "",
            stderr=r["stderr"] or "",
            error=r["error"],
            duration_ms=r["duration_ms"] or 0,
            created_at=r["created_at"],
        )
        for r in rows
    ]


def mark_session_ended(
    conn: sqlite3.Connection,
    session_id: int,
    *,
    end_reason: str,
    summary_status: str,
    summary_path: str | None = None,
    ended_at: str | None = None,
) -> Session:
    ts = ended_at or _fmt()
    conn.execute(
        "UPDATE sessions SET ended_at=?, end_reason=?, summary_status=?, summary_path=? WHERE id=?",
        (ts, end_reason, summary_status, summary_path, session_id),
    )
    conn.commit()
    sess = get_session(conn, session_id)
    if sess is None:
        raise KeyError(f"session {session_id} not found")
    return sess


def session_token_totals(conn: sqlite3.Connection, session_id: int) -> tuple[int, int, float | None]:
    row = conn.execute(
        "SELECT COALESCE(SUM(input_tokens), 0) AS tin, "
        "       COALESCE(SUM(output_tokens), 0) AS tout, "
        "       SUM(cost_usd) AS total_cost, "
        "       COUNT(cost_usd) AS priced_calls "
        "FROM model_calls WHERE session_id=?",
        (session_id,),
    ).fetchone()
    if row is None:
        return 0, 0, None
    cost = float(row["total_cost"]) if (row["priced_calls"] or 0) > 0 and row["total_cost"] is not None else None
    return int(row["tin"] or 0), int(row["tout"] or 0), cost


def get_session_detail(conn: sqlite3.Connection, session_id: int) -> SessionDetail | None:
    sess = get_session(conn, session_id)
    if sess is None:
        return None
    wr = session_write_report(conn, session_id)
    tin, tout, cost = session_token_totals(conn, session_id)
    return SessionDetail(
        session=sess,
        messages=get_messages(conn, session_id),
        executed_code=get_executed_code(conn, session_id),
        created_files=wr.created_files,
        approvals=wr.approvals,
        repo_edits=wr.repo_edits,
        tokens_in=tin,
        tokens_out=tout,
        total_cost_usd=cost,
    )
