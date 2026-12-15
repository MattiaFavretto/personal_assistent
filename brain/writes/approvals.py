"""Blocking approval broker backed by SQLite `approvals` table."""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ApprovalRequest:
    id: int
    session_id: int | None
    action: str
    payload: dict
    status: str
    created_at: str


class ApprovalBroker:
    """Coordinates blocking user approval for write/git operations."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        decider: Callable[[ApprovalRequest], bool] | None = None,
        on_event: Callable[[dict], None] | None = None,
        timeout_s: float = 300.0,
    ):
        self.conn = conn
        self.decider = decider
        self.on_event = on_event
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._waiters: dict[int, tuple[threading.Event, bool | None, str]] = {}

    def request(self, session_id: int | None, action: str, payload: dict) -> tuple[ApprovalRequest, bool, str]:
        """Insert a pending approval row and block until decided or timed out.

        Returns (ApprovalRequest, approved, decision_note).
        """
        created = _now()
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO approvals(session_id, action, payload_json, status, created_at) "
                "VALUES (?,?,?,?,?)",
                (session_id, action, json.dumps(payload), "pending", created),
            )
            self.conn.commit()
            approval_id = int(cur.lastrowid)  # type: ignore[arg-type]

        req = ApprovalRequest(
            id=approval_id,
            session_id=session_id,
            action=action,
            payload=dict(payload),
            status="pending",
            created_at=created,
        )

        if self.decider is not None:
            approved = bool(self.decider(req))
            return req, approved, ""

        ev = threading.Event()
        with self._lock:
            self._waiters[approval_id] = (ev, None, "")

        if self.on_event is not None:
            self.on_event({
                "type": "approval_required",
                "approval_id": approval_id,
                "session_id": session_id,
                "action": action,
                "payload": payload,
            })

        signaled = ev.wait(timeout=self.timeout_s)
        with self._lock:
            _, decision, note = self._waiters.pop(approval_id, (ev, None, ""))
        if not signaled or decision is None:
            return req, False, note or "approval timed out"
        return req, bool(decision), note

    def decide(self, approval_id: int, approved: bool, note: str = "") -> bool:
        """Supply a user decision (called from UI/API/another thread). Returns True if a waiter was woken."""
        with self._lock:
            entry = self._waiters.get(approval_id)
            if entry is not None:
                ev, _, _ = entry
                self._waiters[approval_id] = (ev, bool(approved), note)
                ev.set()
                return True
        return False

    def finalize(
        self,
        approval_id: int,
        status: str,
        extra_payload: dict | None = None,
    ) -> None:
        """Record final outcome ('applied' | 'rejected' | 'failed') in SQLite."""
        with self._lock:
            row = self.conn.execute(
                "SELECT payload_json FROM approvals WHERE id=?", (approval_id,)
            ).fetchone()
            payload = json.loads(row["payload_json"]) if row and row["payload_json"] else {}
            if extra_payload:
                payload.update(extra_payload)
            self.conn.execute(
                "UPDATE approvals SET status=?, payload_json=?, decided_at=? WHERE id=?",
                (status, json.dumps(payload), _now(), approval_id),
            )
            self.conn.commit()
