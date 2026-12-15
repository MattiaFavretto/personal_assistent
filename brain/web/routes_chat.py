"""Chat, sessions, SSE streaming, source preview, and approval routes."""
from __future__ import annotations

import json
import os
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from brain.actions import ActionError
from brain.helpers import HelperContext, call
from brain.helpers.context import PathNotAllowed
from brain.sessions import get_session, get_session_detail, list_sessions

from .state import WebState

router = APIRouter(prefix="/api", tags=["chat"])


def _state(req: Request) -> WebState:
    return req.app.state.web


class CreateSessionBody(BaseModel):
    topic: str | None = None
    action: str = "ask"
    title: str | None = None
    profile: str | None = None
    role_overrides: dict[str, str] | None = None


class SendMessageBody(BaseModel):
    text: str
    two_phase: bool | None = None


class DecideApprovalBody(BaseModel):
    approved: bool
    note: str = ""


def _serialize_session(s) -> dict:
    return {
        "id": s.id,
        "title": s.title,
        "topic": s.topic,
        "action": s.action,
        "model_overrides": s.model_overrides,
        "created_at": s.created_at,
        "updated_at": s.updated_at,
        "ended_at": s.ended_at,
        "end_reason": s.end_reason,
        "summary_status": s.summary_status,
        "summary_path": s.summary_path,
        "is_active": s.is_active,
    }


def _topic_tree(state: WebState) -> tuple[list[dict], list[str]]:
    resolver = HelperContext(state.cfg, state.conn, storage=state.storage).resolver
    flat: list[str] = []

    def walk(topic: str | None) -> list[dict]:
        nodes: list[dict] = []
        children = resolver.list_subtopics(topic)
        for ch in children:
            flat.append(ch)
            nodes.append({"topic": ch, "name": ch.rsplit("/", 1)[-1], "children": walk(ch)})
        return nodes

    tree = walk(None)
    return tree, flat


@router.get("/topics")
def get_topics(request: Request) -> dict:
    st = _state(request)
    tree, flat = _topic_tree(st)
    return {"tree": tree, "topics": flat}


@router.get("/actions")
def get_actions(request: Request) -> dict:
    return {"actions": _state(request).enabled_actions()}


@router.get("/profiles")
def get_profiles(request: Request) -> dict:
    st = _state(request)
    profiles = {
        name: {
            "adapter": p.adapter,
            "model": p.model,
            "max_tokens": p.max_tokens,
            "stream": p.stream,
            "vision": p.vision,
        }
        for name, p in st.cfg.models.profiles.items()
    }
    return {"profiles": profiles, "roles": dict(st.cfg.models.roles)}


@router.get("/sessions")
def get_sessions(request: Request, q: str = "", limit: int = 50) -> dict:
    st = _state(request)
    term = q.strip().lower()
    sessions = list_sessions(st.conn, limit=max(1, min(limit, 200)))
    if term:
        matched = []
        for s in sessions:
            hay = " ".join(
                x for x in (s.title or "", s.topic or "", s.action, s.summary_path or "") if x
            ).lower()
            if term in hay:
                matched.append(s)
                continue
            hit = st.conn.execute(
                "SELECT 1 FROM messages WHERE session_id=? AND lower(content) LIKE ? LIMIT 1",
                (s.id, f"%{term}%"),
            ).fetchone()
            if hit is not None:
                matched.append(s)
                continue
            chit = st.conn.execute(
                "SELECT 1 FROM session_code WHERE session_id=? AND lower(code) LIKE ? LIMIT 1",
                (s.id, f"%{term}%"),
            ).fetchone()
            if chit is not None:
                matched.append(s)
        sessions = matched
    return {"sessions": [_serialize_session(s) for s in sessions]}


@router.post("/sessions")
def create_session_route(body: CreateSessionBody, request: Request) -> dict:
    st = _state(request)
    mgr = st.session_manager()
    try:
        sess, _ = mgr.start_session(
            topic=body.topic or None,
            action=body.action,
            title=body.title,
            profile=body.profile or None,
            role_overrides=body.role_overrides or None,
        )
    except (ValueError, ActionError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"session": _serialize_session(sess)}


@router.get("/sessions/{session_id}")
def get_session_route(session_id: int, request: Request) -> dict:
    st = _state(request)
    det = get_session_detail(st.conn, session_id)
    if det is None:
        raise HTTPException(status_code=404, detail=f"session {session_id} not found")
    return {
        "session": _serialize_session(det.session),
        "messages": [
            {"id": m.id, "role": m.role, "content": m.content, "created_at": m.created_at}
            for m in det.messages
        ],
        "executed_code": [
            {
                "id": c.id,
                "iteration": c.iteration,
                "role": c.role,
                "code": c.code,
                "ok": c.ok,
                "stdout": c.stdout,
                "stderr": c.stderr,
                "error": c.error,
                "duration_ms": c.duration_ms,
                "created_at": c.created_at,
            }
            for c in det.executed_code
        ],
        "created_files": det.created_files,
        "approvals": det.approvals,
        "repo_edits": det.repo_edits,
        "tokens_in": det.tokens_in,
        "tokens_out": det.tokens_out,
        "total_cost_usd": det.total_cost_usd,
    }


@router.post("/sessions/{session_id}/messages")
def send_message_route(session_id: int, body: SendMessageBody, request: Request) -> dict:
    st = _state(request)
    sess = get_session(st.conn, session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail=f"session {session_id} not found")
    if not sess.is_active:
        raise HTTPException(status_code=400, detail="session has already ended (read-only)")
    if not body.text.strip():
        raise HTTPException(status_code=400, detail="message text cannot be empty")
    run = st.start_chat_run(session_id, body.text, two_phase=body.two_phase)
    return {"run_id": run.run_id, "session_id": session_id}


@router.get("/runs/{run_id}")
def get_run_snapshot(run_id: str, request: Request) -> dict:
    st = _state(request)
    run = st.runs.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    with run.cond:
        return {"run_id": run.run_id, "session_id": run.session_id, "status": run.status, "events": list(run.events)}


@router.get("/runs/{run_id}/events")
def stream_run_events(run_id: str, request: Request) -> StreamingResponse:
    st = _state(request)
    run = st.runs.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")

    def event_stream():
        idx = 0
        while True:
            with run.cond:
                while idx >= len(run.events) and run.status == "running":
                    run.cond.wait(timeout=0.5)
                batch = run.events[idx:]
                idx = len(run.events)
                finished = run.status != "running"
            for ev in batch:
                yield f"data: {json.dumps(ev)}\n\n"
            if finished and idx >= len(run.events):
                break

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/sessions/{session_id}/end")
def end_session_route(session_id: int, request: Request) -> dict:
    st = _state(request)
    mgr = st.session_manager()
    try:
        rep = mgr.end_session(session_id, reason="explicit")
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return {
        "session": _serialize_session(rep.session),
        "end_reason": rep.end_reason,
        "summary_written": rep.summary_written,
        "summary_path": rep.summary_path,
        "summary_message": rep.summary_message,
        "tokens_in": rep.tokens_in,
        "tokens_out": rep.tokens_out,
        "total_cost_usd": rep.total_cost_usd,
        "write_report": {
            "created_files": rep.write_report.created_files,
            "repo_edits": rep.write_report.repo_edits,
            "approvals": rep.write_report.approvals,
            "markdown": rep.write_report.format_markdown(),
        },
        "markdown": rep.format_markdown(),
    }


@router.get("/approvals/pending")
def list_pending_approvals(request: Request, session_id: int | None = None) -> dict:
    st = _state(request)
    items = [
        ev for ev in st.pending_approvals.values()
        if session_id is None or ev.get("session_id") == session_id
    ]
    return {"pending": items}


@router.post("/approvals/{approval_id}/decide")
def decide_approval_route(approval_id: int, body: DecideApprovalBody, request: Request) -> dict:
    st = _state(request)
    woke = st.decide_approval(approval_id, body.approved, note=body.note)
    if not woke:
        raise HTTPException(status_code=404, detail=f"no pending approval waiter for id {approval_id}")
    return {"approval_id": approval_id, "approved": body.approved, "ok": True}


@router.get("/sources/preview")
def preview_source(request: Request, path: str) -> dict:
    st = _state(request)
    hctx = HelperContext(st.cfg, st.conn, storage=st.storage)
    raw = path.strip()
    if not raw:
        raise HTTPException(status_code=400, detail="empty path")

    # Handle repo:rel_path references (optional 'repo:' prefix)
    if ":" in raw and not raw.startswith("/"):
        repo_part, _, rel_part = raw.partition(":")
        if repo_part == "repo" and ":" in rel_part:
            repo_part, _, rel_part = rel_part.partition(":")
        try:
            content = call(hctx, "repo_read", [repo_part, rel_part], {"max_chars": 8000})
            return {"path": raw, "badge": "repo", "kind": "code", "content": content}
        except Exception:
            pass

    try:
        real = hctx.resolve_path(raw)
    except (PathNotAllowed, ValueError) as e:
        raise HTTPException(status_code=403, detail=str(e)) from e

    if not real.is_file():
        raise HTTPException(status_code=404, detail=f"file not found: {raw}")

    src, _ = hctx.locate(real)
    badge = src if src in st.cfg.sources else st.cfg.service_dir_name
    disp = hctx.display(real)
    if real.suffix.lower() == ".pdf":
        content = call(hctx, "read_pdf", [disp], {"max_chars": 8000})
        kind = "pdf"
    else:
        try:
            content = call(hctx, "read_file", [disp], {"max_chars": 8000})
            kind = "text"
        except ValueError as e:
            content = f"[{e}]"
            kind = "binary"
    return {"path": disp, "badge": badge, "kind": kind, "content": content}
