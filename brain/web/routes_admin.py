"""Settings, indexing dashboard, OCR dry-run/confirmation, and usage/cost routes."""
from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ValidationError

from brain.config.schema import BrainConfig, FolderRule
from brain.index import Scanner, status_counts

from .state import WebState

router = APIRouter(prefix="/api", tags=["admin"])


def _state(req: Request) -> WebState:
    return req.app.state.web


class SettingsUpdateBody(BaseModel):
    folder_rules: dict[str, dict[str, Any]] | None = None
    git: dict[str, bool] | None = None
    models: dict[str, Any] | None = None
    scheduler: dict[str, Any] | None = None
    sandbox: dict[str, Any] | None = None
    sessions: dict[str, Any] | None = None
    writes: dict[str, Any] | None = None


class IndexingTriggerBody(BaseModel):
    topic: str | None = None
    no_ocr: bool = False
    yes: bool = False
    force: bool = False


def _folder_settings_tree(cfg: BrainConfig) -> list[dict]:
    """List root + discovered topic folders with effective vs overridden rule flags."""
    topics: set[str] = {""}
    topics.update(cfg.categories)
    for key in cfg.folder_rules:
        _, t = (key.split(":", 1) if ":" in key and key.split(":", 1)[0] in cfg.sources else (None, key))
        topics.add(t.strip("/"))
    for src in cfg.sources:
        base = cfg.drive_root / src
        if not base.is_dir():
            continue
        for cat in cfg.categories:
            cd = base / cat
            if not cd.is_dir():
                continue
            topics.add(cat)
            for root_dir, _, _ in cd.walk():
                rel = root_dir.relative_to(base).as_posix()
                if not any(part.startswith(".") for part in rel.split("/")):
                    topics.add(rel)

    rows = []
    for t in sorted(topics):
        eff = cfg.rule_for(t)
        explicit = cfg.folder_rules.get(t)
        rows.append({
            "folder": t or "(root)",
            "key": t,
            "index_enabled": eff.index_enabled,
            "index_enabled_overridden": explicit is not None and explicit.index.enabled is not None,
            "detail": eff.index_detail,
            "detail_overridden": explicit is not None and explicit.index.detail is not None,
            "ocr_enabled": eff.ocr_enabled,
            "ocr_enabled_overridden": explicit is not None and explicit.ocr.enabled is not None,
        })
    return rows


@router.get("/settings")
def get_settings(request: Request) -> dict:
    st = _state(request)
    cfg = st.cfg
    root_eff = cfg.rule_for("")
    # Never expose secret values; ProfileConfig only stores api_key_env name
    return {
        "config_path": str(st.config_path) if st.config_path else None,
        "folders": _folder_settings_tree(cfg),
        "folder_rules": {k: v.model_dump(mode="json") for k, v in cfg.folder_rules.items()},
        "git": {
            "edit_with_unpushed_commits": root_eff.git_edit_with_unpushed_commits,
            "edit_with_dirty_tree": root_eff.git_edit_with_dirty_tree,
        },
        "models": cfg.models.model_dump(mode="json"),
        "scheduler": cfg.scheduler.model_dump(mode="json"),
        "sandbox": cfg.sandbox.model_dump(mode="json"),
        "sessions": cfg.sessions.model_dump(mode="json"),
        "writes": cfg.writes.model_dump(mode="json"),
    }


@router.put("/settings")
def update_settings(body: SettingsUpdateBody, request: Request) -> dict:
    st = _state(request)
    raw = st.cfg.model_dump(mode="json")

    if body.folder_rules is not None:
        raw["folder_rules"] = body.folder_rules
    if body.git is not None:
        rules = dict(raw.get("folder_rules") or {})
        root_rule = dict(rules.get("") or {})
        root_rule["git"] = {
            **(root_rule.get("git") or {}),
            **body.git,
        }
        rules[""] = root_rule
        raw["folder_rules"] = rules
    if body.models is not None:
        raw["models"] = body.models
    if body.scheduler is not None:
        raw["scheduler"] = body.scheduler
    if body.sandbox is not None:
        raw["sandbox"] = body.sandbox
    if body.sessions is not None:
        raw["sessions"] = body.sessions
    if body.writes is not None:
        raw["writes"] = body.writes

    try:
        new_cfg = BrainConfig.model_validate(raw)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    st.apply_updated_config(new_cfg)
    return {"ok": True, "settings": get_settings(request)}


@router.get("/indexing/status")
def indexing_status(request: Request, limit_runs: int = 20) -> dict:
    st = _state(request)
    pending = status_counts(st.conn, depth=2)
    file_rows = st.conn.execute(
        "SELECT COUNT(*) AS n FROM files WHERE status != 'deleted'"
    ).fetchone()
    folder_rows = st.conn.execute("SELECT COUNT(*) AS n FROM folders").fetchone()
    runs = []
    for r in st.conn.execute(
        "SELECT id, kind, started_at, finished_at, stats_json FROM runs ORDER BY id DESC LIMIT ?",
        (limit_runs,),
    ).fetchall():
        stats = json.loads(r["stats_json"]) if r["stats_json"] else {}
        runs.append({
            "id": r["id"],
            "kind": r["kind"],
            "started_at": r["started_at"],
            "finished_at": r["finished_at"],
            "stats": stats,
        })
    jobs = [
        {"job_id": j.job_id, "kind": j.kind, "status": j.status, "result": j.result, "error": j.error}
        for j in list(st.indexing_jobs.values())[-10:][::-1]
    ]
    return {
        "pending_by_topic": pending,
        "total_files": int(file_rows["n"] if file_rows else 0),
        "total_folders": int(folder_rows["n"] if folder_rows else 0),
        "runs": runs,
        "jobs": jobs,
    }


@router.post("/indexing/scan")
def run_scan_route(body: IndexingTriggerBody, request: Request) -> dict:
    st = _state(request)
    rep = Scanner(st.cfg, st.conn, storage=st.storage).scan(topic=body.topic)
    return {"stats": rep.stats(), "errors": rep.errors}


@router.post("/indexing/init")
def run_init_route(body: IndexingTriggerBody, request: Request) -> dict:
    st = _state(request)
    job = st.start_indexing_job(
        "init",
        lambda pipe: pipe.init(
            topic=body.topic,
            run_ocr_step=not body.no_ocr,
            confirm_ocr=None if body.yes else (lambda _plan: False),
            force=body.force,
        ),
    )
    return {"job_id": job.job_id, "status": job.status}


@router.post("/indexing/update")
def run_update_route(body: IndexingTriggerBody, request: Request) -> dict:
    st = _state(request)
    job = st.start_indexing_job(
        "update",
        lambda pipe: pipe.update(topic=body.topic, force=body.force),
    )
    return {"job_id": job.job_id, "status": job.status}


@router.post("/indexing/ocr/dry-run")
def ocr_dry_run_route(body: IndexingTriggerBody, request: Request) -> dict:
    st = _state(request)
    from brain.indexing import IndexingPipeline

    plan, _ = IndexingPipeline(st.cfg, st.conn, st.router, storage=st.storage).ocr(
        topic=body.topic, dry_run=True, force=body.force
    )
    return {
        "total_files": plan.total_files,
        "total_pages": plan.total_pages,
        "skipped_up_to_date": plan.skipped_up_to_date,
        "est_input_tokens": plan.est_input_tokens,
        "est_output_tokens": plan.est_output_tokens,
        "estimated_cost_usd": plan.estimated_cost_usd,
        "errors": plan.errors,
        "items": [
            {
                "source": it.source,
                "rel_path": it.rel_path,
                "total_pages": it.total_pages,
                "pages_to_ocr": len(it.pages_to_ocr),
                "reason": it.reason,
            }
            for it in plan.items
        ],
    }


@router.post("/indexing/ocr/run")
def ocr_run_route(body: IndexingTriggerBody, request: Request) -> dict:
    st = _state(request)
    job = st.start_indexing_job(
        "ocr",
        lambda pipe: pipe.ocr(topic=body.topic, dry_run=False, force=body.force)[1],
    )
    return {"job_id": job.job_id, "status": job.status}


@router.get("/indexing/jobs/{job_id}")
def get_indexing_job(job_id: str, request: Request) -> dict:
    st = _state(request)
    job = st.indexing_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return {"job_id": job.job_id, "kind": job.kind, "status": job.status, "result": job.result, "error": job.error}


@router.get("/usage")
def usage_stats(request: Request) -> dict:
    st = _state(request)
    conn = st.conn
    per_session = [
        {
            "session_id": r["session_id"],
            "title": r["title"],
            "topic": r["topic"],
            "action": r["action"],
            "calls": int(r["calls"]),
            "input_tokens": int(r["tin"] or 0),
            "output_tokens": int(r["tout"] or 0),
            "cached_tokens": int(r["tcached"] or 0),
            "cost_usd": float(r["cost"]) if r["cost"] is not None else None,
        }
        for r in conn.execute(
            "SELECT mc.session_id, s.title, s.topic, s.action, COUNT(*) AS calls, "
            "  COALESCE(SUM(mc.input_tokens), 0) AS tin, "
            "  COALESCE(SUM(mc.output_tokens), 0) AS tout, "
            "  COALESCE(SUM(mc.cached_tokens), 0) AS tcached, "
            "  SUM(mc.cost_usd) AS cost "
            "FROM model_calls mc LEFT JOIN sessions s ON s.id = mc.session_id "
            "GROUP BY mc.session_id ORDER BY COALESCE(mc.session_id, 0) DESC"
        ).fetchall()
    ]
    per_role = [
        {
            "role": r["role"],
            "calls": int(r["calls"]),
            "input_tokens": int(r["tin"] or 0),
            "output_tokens": int(r["tout"] or 0),
            "cached_tokens": int(r["tcached"] or 0),
            "cost_usd": float(r["cost"]) if r["cost"] is not None else None,
        }
        for r in conn.execute(
            "SELECT role, COUNT(*) AS calls, "
            "  COALESCE(SUM(input_tokens), 0) AS tin, "
            "  COALESCE(SUM(output_tokens), 0) AS tout, "
            "  COALESCE(SUM(cached_tokens), 0) AS tcached, "
            "  SUM(cost_usd) AS cost "
            "FROM model_calls GROUP BY role ORDER BY role"
        ).fetchall()
    ]
    per_day = [
        {
            "day": r["day"],
            "calls": int(r["calls"]),
            "input_tokens": int(r["tin"] or 0),
            "output_tokens": int(r["tout"] or 0),
            "cached_tokens": int(r["tcached"] or 0),
            "cost_usd": float(r["cost"]) if r["cost"] is not None else None,
        }
        for r in conn.execute(
            "SELECT substr(ts, 1, 10) AS day, COUNT(*) AS calls, "
            "  COALESCE(SUM(input_tokens), 0) AS tin, "
            "  COALESCE(SUM(output_tokens), 0) AS tout, "
            "  COALESCE(SUM(cached_tokens), 0) AS tcached, "
            "  SUM(cost_usd) AS cost "
            "FROM model_calls GROUP BY day ORDER BY day DESC"
        ).fetchall()
    ]
    tot = conn.execute(
        "SELECT COUNT(*) AS calls, COALESCE(SUM(input_tokens), 0) AS tin, "
        "  COALESCE(SUM(output_tokens), 0) AS tout, "
        "  COALESCE(SUM(cached_tokens), 0) AS tcached, SUM(cost_usd) AS cost "
        "FROM model_calls"
    ).fetchone()
    totals = {
        "calls": int(tot["calls"] or 0) if tot else 0,
        "input_tokens": int(tot["tin"] or 0) if tot else 0,
        "output_tokens": int(tot["tout"] or 0) if tot else 0,
        "cached_tokens": int(tot["tcached"] or 0) if tot else 0,
        "cost_usd": float(tot["cost"]) if (tot and tot["cost"] is not None) else None,
    }
    return {
        "totals": totals,
        "per_session": per_session,
        "per_role": per_role,
        "per_day": per_day,
    }
