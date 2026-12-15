"""Audit logging and end-of-session write reports."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record_created_file(
    conn: sqlite3.Connection,
    *,
    session_id: int | None,
    path: str,
    sha256: str,
    purpose: str = "",
) -> int:
    cur = conn.execute(
        "INSERT INTO created_files(session_id, path, sha256, purpose, created_at) VALUES (?,?,?,?,?)",
        (session_id, path, sha256, purpose, _now()),
    )
    conn.commit()
    return int(cur.lastrowid)  # type: ignore[arg-type]


def record_audit_entry(
    conn: sqlite3.Connection,
    *,
    session_id: int | None,
    action: str,
    status: str,
    payload: dict,
) -> int:
    """Record a completed write/git audit row ('applied' | 'rejected' | 'failed')."""
    now = _now()
    cur = conn.execute(
        "INSERT INTO approvals(session_id, action, payload_json, status, created_at, decided_at) "
        "VALUES (?,?,?,?,?,?)",
        (session_id, action, json.dumps(payload), status, now, now),
    )
    conn.commit()
    return int(cur.lastrowid)  # type: ignore[arg-type]


@dataclass
class SessionWriteReport:
    session_id: int
    created_files: list[dict] = field(default_factory=list)
    repo_edits: list[dict] = field(default_factory=list)
    approvals: list[dict] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not (self.created_files or self.repo_edits or self.approvals)

    def format_markdown(self) -> str:
        if self.is_empty:
            return ""
        lines: list[str] = ["## Session Write Report"]
        if self.created_files:
            lines.append("### Created Files")
            for cf in self.created_files:
                purpose = f" — {cf['purpose']}" if cf.get("purpose") else ""
                lines.append(f"- `{cf['path']}`{purpose}")
        if self.repo_edits:
            lines.append("### Repository Edits")
            for re_item in self.repo_edits:
                lines.append(
                    f"- `{re_item.get('repo')}:{re_item.get('path')}` "
                    f"[{re_item.get('status')}] (branch: {re_item.get('branch', '?')})"
                )
                diff = re_item.get("diff")
                if diff:
                    lines.append(f"```diff\n{diff.rstrip()}\n```")
        if self.approvals:
            lines.append("### Approval Requests")
            for ap in self.approvals:
                p = ap.get("payload") or {}
                target = p.get("path") or p.get("repo") or ""
                reason = f" ({p['reason']})" if p.get("reason") else ""
                lines.append(f"- `{ap['action']}` `{target}` -> **{ap['status']}**{reason}")
                if ap["status"] == "applied" and p.get("diff"):
                    lines.append(f"```diff\n{p['diff'].rstrip()}\n```")
        return "\n".join(lines)


def session_write_report(conn: sqlite3.Connection, session_id: int) -> SessionWriteReport:
    """Build a report of all created files, repo edits, and approvals for ``session_id``."""
    rep = SessionWriteReport(session_id=session_id)
    for r in conn.execute(
        "SELECT id, path, sha256, purpose, created_at FROM created_files WHERE session_id=? ORDER BY id",
        (session_id,),
    ).fetchall():
        rep.created_files.append({
            "id": r["id"],
            "path": r["path"],
            "sha256": r["sha256"],
            "purpose": r["purpose"] or "",
            "created_at": r["created_at"],
        })

    for r in conn.execute(
        "SELECT id, action, payload_json, status, created_at, decided_at "
        "FROM approvals WHERE session_id=? ORDER BY id",
        (session_id,),
    ).fetchall():
        payload = json.loads(r["payload_json"]) if r["payload_json"] else {}
        if r["action"] == "repo_edit":
            rep.repo_edits.append({
                "id": r["id"],
                "status": r["status"],
                "created_at": r["created_at"],
                **payload,
            })
        elif r["action"] != "create_file":
            rep.approvals.append({
                "id": r["id"],
                "action": r["action"],
                "status": r["status"],
                "payload": payload,
                "created_at": r["created_at"],
                "decided_at": r["decided_at"],
            })
    return rep
