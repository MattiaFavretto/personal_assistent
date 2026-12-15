"""Shared application state for the FastAPI localhost Web UI."""
from __future__ import annotations

import logging
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from brain.actions import ActionRegistry
from brain.config.schema import BrainConfig
from brain.fs.storage import LocalStorage, Storage, atomic_write_text
from brain.indexing import DailyScheduler, IndexingPipeline
from brain.models import ModelRouter
from brain.sandbox import Sandbox
from brain.sessions import SessionManager
from brain.writes import ApprovalBroker

log = logging.getLogger("brain.web")


def _extract_citations(text: str, sources: list[str], service_dir_name: str) -> list[str]:
    src_alt = "|".join(re.escape(s) for s in [*sources, service_dir_name])
    pat = re.compile(rf"\b(?:{src_alt})/[A-Za-z0-9_.\-/]+")
    seen: list[str] = []
    for hit in pat.findall(text):
        cleaned = hit.rstrip(".,;:)]}'\"`")
        if cleaned not in seen:
            seen.append(cleaned)
    return seen


@dataclass
class ChatRun:
    run_id: str
    session_id: int
    status: str = "running"  # running | done | error
    events: list[dict] = field(default_factory=list)
    cond: threading.Condition = field(default_factory=threading.Condition)

    def push(self, ev: dict) -> None:
        with self.cond:
            self.events.append(ev)
            self.cond.notify_all()

    def finish(self, status: str) -> None:
        with self.cond:
            self.status = status
            self.cond.notify_all()


@dataclass
class IndexingJob:
    job_id: str
    kind: str
    status: str = "running"  # running | done | error
    result: dict | None = None
    error: str | None = None


class WebState:
    """Thread-safe container holding config, DB connection, router, active runs, and approvals."""

    def __init__(
        self,
        cfg: BrainConfig,
        conn: sqlite3.Connection,
        *,
        config_path: Path | None = None,
        router: ModelRouter | None = None,
        storage: Storage | None = None,
        sandbox: Sandbox | None = None,
        start_scheduler: bool = False,
    ):
        self.cfg = cfg
        self.conn = conn
        self.config_path = config_path
        self.storage = storage or LocalStorage()
        self.sandbox = sandbox
        self.router = router or ModelRouter(cfg, conn)
        self._lock = threading.Lock()
        self.runs: dict[str, ChatRun] = {}
        self.session_active_run: dict[int, str] = {}
        self.pending_approvals: dict[int, dict] = {}
        self.indexing_jobs: dict[str, IndexingJob] = {}
        self.approval_broker = ApprovalBroker(
            conn,
            on_event=self._on_approval_event,
            timeout_s=cfg.writes.approval_timeout_s,
        )
        self.scheduler: DailyScheduler | None = None
        if start_scheduler and cfg.scheduler.enabled:
            self._restart_scheduler()

    def _restart_scheduler(self) -> None:
        if self.scheduler is not None:
            self.scheduler.stop()
            self.scheduler = None
        if self.cfg.scheduler.enabled:
            self.scheduler = DailyScheduler(self.cfg, router=self.router, storage=self.storage)
            self.scheduler.start()

    def shutdown(self) -> None:
        if self.scheduler is not None:
            self.scheduler.stop()

    def session_manager(self) -> SessionManager:
        return SessionManager(
            self.cfg,
            self.conn,
            self.router,
            storage=self.storage,
            sandbox=self.sandbox,
            approval_broker=self.approval_broker,
        )

    def _on_approval_event(self, ev: dict) -> None:
        aid = ev.get("approval_id")
        sid = ev.get("session_id")
        with self._lock:
            if aid is not None:
                self.pending_approvals[int(aid)] = dict(ev)
            run_id = self.session_active_run.get(int(sid)) if sid is not None else None
            run = self.runs.get(run_id) if run_id else None
        if run is not None:
            run.push(ev)

    def decide_approval(self, approval_id: int, approved: bool, note: str = "") -> bool:
        with self._lock:
            self.pending_approvals.pop(approval_id, None)
        return self.approval_broker.decide(approval_id, approved, note=note)

    def start_chat_run(self, session_id: int, text: str, *, two_phase: bool | None = None) -> ChatRun:
        run_id = uuid.uuid4().hex[:12]
        run = ChatRun(run_id=run_id, session_id=session_id)
        with self._lock:
            self.runs[run_id] = run
            self.session_active_run[session_id] = run_id

        def worker() -> None:
            try:
                mgr = self.session_manager()
                res, _ = mgr.send_message(
                    session_id,
                    text,
                    on_event=run.push,
                    approval_broker=self.approval_broker,
                    two_phase=two_phase,
                )
                _, _, call_cost = mgr.conn.execute(
                    "SELECT 0, 0, SUM(cost_usd) FROM model_calls WHERE session_id=?",
                    (session_id,),
                ).fetchone()
                sources = _extract_citations(res.text, self.cfg.sources, self.cfg.service_dir_name)
                run.push({
                    "type": "done",
                    "result": {
                        "text": res.text,
                        "stop_reason": res.stop_reason,
                        "iterations": res.iterations,
                        "input_tokens": res.input_tokens,
                        "output_tokens": res.output_tokens,
                        "duration_s": round(res.duration_s, 3),
                        "session_cost_usd": float(call_cost) if call_cost is not None else None,
                        "sources": sources,
                        "steps": [
                            {
                                "kind": s.kind,
                                "iteration": s.iteration,
                                "role": s.role,
                                "code": s.code,
                                "result": s.result,
                                "text": s.text,
                                "input_tokens": s.input_tokens,
                                "output_tokens": s.output_tokens,
                            }
                            for s in res.steps
                        ],
                        "write_report": (
                            {
                                "created_files": res.write_report.created_files,
                                "repo_edits": res.write_report.repo_edits,
                                "approvals": res.write_report.approvals,
                                "markdown": res.write_report.format_markdown(),
                            }
                            if res.write_report is not None
                            else None
                        ),
                    },
                })
                run.finish("done")
            except Exception as e:
                log.exception("chat run %s failed", run_id)
                run.push({"type": "error", "message": str(e)})
                run.finish("error")
            finally:
                with self._lock:
                    if self.session_active_run.get(session_id) == run_id:
                        self.session_active_run.pop(session_id, None)

        threading.Thread(target=worker, daemon=True, name=f"brain-chat-{run_id}").start()
        return run

    def apply_updated_config(self, new_cfg: BrainConfig) -> None:
        """Persist validated config atomically to `config_path` (if set) and apply live without restart."""
        raw = new_cfg.model_dump(mode="json")
        # Normalize Path fields back to clean strings
        if self.config_path is not None:
            atomic_write_text(self.config_path, yaml.safe_dump(raw, sort_keys=False))
        with self._lock:
            self.cfg = new_cfg
            self.router.cfg = new_cfg
            self.approval_broker.timeout_s = new_cfg.writes.approval_timeout_s
        if self.scheduler is not None or new_cfg.scheduler.enabled:
            self._restart_scheduler()

    def start_indexing_job(self, kind: str, fn) -> IndexingJob:
        job_id = uuid.uuid4().hex[:10]
        job = IndexingJob(job_id=job_id, kind=kind)
        with self._lock:
            self.indexing_jobs[job_id] = job

        def runner() -> None:
            try:
                pipe = IndexingPipeline(self.cfg, self.conn, self.router, storage=self.storage)
                rep = fn(pipe)
                job.result = {
                    "kind": rep.kind,
                    "files_scanned": rep.files_scanned,
                    "files_transcribed": rep.files_transcribed,
                    "pages_transcribed": rep.pages_transcribed,
                    "repos_indexed": rep.repos_indexed,
                    "folders_indexed": rep.folders_indexed,
                    "tokens_in": rep.tokens_in,
                    "tokens_out": rep.tokens_out,
                    "cost_usd": rep.cost_usd,
                    "duration_s": round(rep.duration_s, 3),
                    "errors": rep.errors,
                }
                job.status = "done"
            except Exception as e:
                job.status = "error"
                job.error = str(e)

        threading.Thread(target=runner, daemon=True, name=f"brain-idx-{job_id}").start()
        return job

    def enabled_actions(self) -> list[dict]:
        reg = ActionRegistry.from_config(self.cfg)
        return [
            {
                "id": a.id,
                "name": a.name,
                "description": a.description,
                "loop_mode": a.loop_mode,
                "knowledge_bound": a.knowledge_bound,
                "requires_topic": a.requires_topic,
            }
            for a in reg.list(include_disabled=False)
        ]
