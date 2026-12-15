"""Session lifecycle manager: start, send messages, explicit/timeout end, and end-of-chat report."""
from __future__ import annotations

import logging
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Callable

from brain.actions import ActionRegistry
from brain.config.schema import BrainConfig
from brain.fs.storage import LocalStorage, Storage
from brain.helpers import HelperContext
from brain.models import ModelRouter
from brain.sandbox import Sandbox
from brain.writes import ApprovalBroker, SessionWriteReport, session_write_report

if TYPE_CHECKING:
    from brain.agent import AgentResult, Conversation

from .store import (
    Session,
    append_message,
    create_session,
    get_executed_code,
    get_messages,
    get_session,
    list_stale_sessions,
    mark_session_ended,
    session_token_totals,
    utc_now,
)
from .summarizer import maybe_summarize_session

log = logging.getLogger("brain.sessions")


@dataclass
class SessionEndReport:
    session: Session
    end_reason: str
    summary_written: bool
    summary_path: str | None
    summary_message: str
    write_report: SessionWriteReport
    tokens_in: int
    tokens_out: int
    total_cost_usd: float | None

    def format_markdown(self) -> str:
        cost_str = f"${self.total_cost_usd:.5f}" if self.total_cost_usd is not None else "n/a"
        lines = [
            f"## Session End Report (session #{self.session.id})",
            f"- **Topic**: {self.session.topic or '(global)'}",
            f"- **Action**: {self.session.action}",
            f"- **Ended**: {self.end_reason}",
            f"- **Summary**: {self.summary_message}",
            f"- **Tokens**: {self.tokens_in} in + {self.tokens_out} out = {self.tokens_in + self.tokens_out} total (cost: {cost_str})",
        ]
        if not self.write_report.is_empty:
            lines.append("")
            lines.append(self.write_report.format_markdown())
        else:
            lines.append("- **Files created / edits / repo diffs**: none")
        return "\n".join(lines)


class SessionManager:
    """Coordinates isolated chat sessions, topic scoping, inactivity timeouts, and summaries."""

    def __init__(
        self,
        cfg: BrainConfig,
        conn: sqlite3.Connection,
        router: ModelRouter,
        *,
        storage: Storage | None = None,
        sandbox: Sandbox | None = None,
        approval_broker: ApprovalBroker | None = None,
        now_fn: Callable[[], datetime] = utc_now,
    ):
        self.cfg = cfg
        self.conn = conn
        self.router = router
        self.storage = storage or LocalStorage()
        self.sandbox = sandbox
        self.approval_broker = approval_broker
        self.now_fn = now_fn

    def start_session(
        self,
        *,
        topic: str | None = None,
        action: str = "ask",
        title: str | None = None,
        profile: str | None = None,
        role_overrides: dict[str, str] | None = None,
    ) -> tuple[Session, Conversation]:
        """Start a brand-new session with zero prior chat history."""
        norm_topic: str | None = None
        if topic:
            from brain.fs.topics import TopicResolver

            norm_topic = TopicResolver(self.cfg, self.storage).validate(topic)

        act = ActionRegistry.from_config(self.cfg).get(action)
        overrides: dict = {}
        if profile:
            overrides["profile"] = profile
        if role_overrides:
            overrides["role_overrides"] = dict(role_overrides)

        now_iso = self.now_fn().isoformat(timespec="seconds")
        sess = create_session(
            self.conn,
            action=act.id,
            topic=norm_topic,
            title=title,
            model_overrides=overrides or None,
            created_at=now_iso,
        )
        from brain.agent import Conversation

        return sess, Conversation()

    def _build_conversation_for_session(self, session_id: int) -> "Conversation":
        from brain.agent import Conversation

        conv = Conversation()
        for m in get_messages(self.conn, session_id):
            if m.role == "user":
                conv.add_user(m.content)
            elif m.role == "assistant":
                conv.add_assistant(m.content)
        return conv

    def send_message(
        self,
        session_id: int,
        text: str,
        *,
        conv: "Conversation | None" = None,
        on_event: Callable[[dict], None] | None = None,
        approval_broker: ApprovalBroker | None = None,
        two_phase: bool | None = None,
    ) -> "tuple[AgentResult, Conversation]":
        from brain.agent import AgentLoop, AgentTask
        """Process one user turn within an active session."""
        sess = get_session(self.conn, session_id)
        if sess is None:
            raise KeyError(f"session {session_id} not found")
        if not sess.is_active:
            raise ValueError(f"session {session_id} has already ended ({sess.end_reason})")

        conversation = conv if conv is not None else self._build_conversation_for_session(session_id)
        broker = approval_broker or self.approval_broker
        hctx = HelperContext(
            self.cfg,
            self.conn,
            storage=self.storage,
            session_id=sess.id,
            approval_broker=broker,
            default_topic=sess.topic,
        )
        now_iso = self.now_fn().isoformat(timespec="seconds")
        append_message(self.conn, sess.id, "user", text, created_at=now_iso)

        overrides = sess.model_overrides or {}
        loop = AgentLoop(self.router, hctx, sandbox=self.sandbox, cfg=self.cfg)
        task = AgentTask(
            action=sess.action,
            topic=sess.topic,
            profile=overrides.get("profile"),
            role_overrides=overrides.get("role_overrides"),
            two_phase=two_phase,
            session_id=sess.id,
            on_event=on_event,
        )
        res = loop.ask(conversation, text, task)
        reply_iso = self.now_fn().isoformat(timespec="seconds")
        append_message(self.conn, sess.id, "assistant", res.text, created_at=reply_iso)
        return res, conversation

    def end_session(
        self,
        session_id: int,
        *,
        reason: str = "explicit",
        sources_used: list[str] | None = None,
    ) -> SessionEndReport:
        """Finalize a session, run the summarizer role, index summary if any, and build report."""
        sess = get_session(self.conn, session_id)
        if sess is None:
            raise KeyError(f"session {session_id} not found")

        if sess.is_active:
            messages = get_messages(self.conn, sess.id)
            code_steps = get_executed_code(self.conn, sess.id)
            now_dt = self.now_fn()
            sum_written = False
            sum_path: str | None = None
            if messages:
                try:
                    sum_res = maybe_summarize_session(
                        self.cfg,
                        self.conn,
                        self.router,
                        sess,
                        messages,
                        code_steps,
                        now=now_dt,
                        sources_used=sources_used,
                        storage=self.storage,
                    )
                    sum_written = sum_res.written
                    sum_path = sum_res.path
                except ValueError as e:
                    if "has no profile" in str(e):
                        log.warning("end-of-chat summarizer skipped: %s", e)
                    else:
                        raise
            sess = mark_session_ended(
                self.conn,
                sess.id,
                end_reason=reason,
                summary_status="written" if sum_written else "none",
                summary_path=sum_path,
                ended_at=now_dt.isoformat(timespec="seconds"),
            )

        written = sess.summary_status == "written" and bool(sess.summary_path)
        summary_msg = f"summary written: {sess.summary_path}" if written else "nothing new to save"
        wr = session_write_report(self.conn, sess.id)
        tin, tout, cost = session_token_totals(self.conn, sess.id)
        return SessionEndReport(
            session=sess,
            end_reason=sess.end_reason or reason,
            summary_written=written,
            summary_path=sess.summary_path,
            summary_message=summary_msg,
            write_report=wr,
            tokens_in=tin,
            tokens_out=tout,
            total_cost_usd=cost,
        )

    def expire_inactive_sessions(self, timeout_s: float | None = None) -> list[SessionEndReport]:
        """End all active sessions idle longer than ``timeout_s`` (defaults to config setting)."""
        limit = timeout_s if timeout_s is not None else self.cfg.sessions.inactivity_timeout_s
        stale = list_stale_sessions(self.conn, limit, now=self.now_fn())
        reports: list[SessionEndReport] = []
        for s in stale:
            reports.append(self.end_session(s.id, reason="timeout"))
        return reports


class SessionTimeoutMonitor:
    """Periodic background checker that ends inactive sessions after `sessions.inactivity_timeout_s`."""

    def __init__(self, manager: SessionManager, *, poll_interval_s: float = 30.0):
        self.manager = manager
        self.poll_interval_s = max(0.05, poll_interval_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="brain-session-timeout", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.wait(self.poll_interval_s):
            try:
                self.manager.expire_inactive_sessions()
            except Exception:
                log.exception("inactivity sweep failed")
