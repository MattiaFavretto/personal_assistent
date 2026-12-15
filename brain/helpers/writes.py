"""Write helpers executing strictly in the host process (never in the sandbox)."""
from __future__ import annotations

import re

from brain.writes.audit import record_audit_entry, record_created_file
from brain.writes.policy import (
    check_content_size,
    resolve_create_path,
    resolve_modify_path,
    resolve_repo_write_path,
    sha256_bytes,
    unified_diff,
)

from .context import HelperContext
from .registry import helper
from .repos import RepoAccess, open_repo


def _inspect_repo_state(acc: RepoAccess) -> tuple[str, bool, int]:
    """Return (branch_name, dirty, unpushed_commits) for a local git repository."""
    rc, br_out, _ = acc.git.run("symbolic-ref", "--short", "-q", "HEAD")
    branch = br_out.decode("utf-8", "replace").strip() if rc == 0 else "(detached)"

    rc, st_out, _ = acc.git.run("status", "--porcelain=v2", "--branch")
    ahead = 0
    saw_ab = False
    dirty = False
    for line in st_out.decode("utf-8", "replace").splitlines():
        if line.startswith("# branch.ab"):
            saw_ab = True
            m = re.search(r"\+(\d+) -(\d+)", line)
            if m:
                ahead = int(m.group(1))
        elif not line.startswith("#"):
            dirty = True

    if not saw_ab and branch != "(detached)":
        rc_ref, _, _ = acc.git.run("rev-parse", "--verify", "--quiet", f"origin/{branch}")
        if rc_ref == 0:
            rc_cnt, cnt_out, _ = acc.git.run("rev-list", "--count", f"origin/{branch}..HEAD")
            if rc_cnt == 0:
                try:
                    ahead = int(cnt_out.decode().strip())
                except ValueError:
                    pass

    return branch, dirty, ahead


def _maybe_commit_v2(acc: RepoAccess, rel_path: str, message: str) -> None:
    """EXTENSION POINT (v2): auto-commit/branch/push is intentionally disabled in v1."""
    return None


@helper("write")
def create_file(ctx: HelperContext, path: str, content: str, reason: str = "") -> dict:
    """Create a new file inside _brain, a local repo, or config writes.allowed_dirs (logged in created_files)."""
    try:
        data = check_content_size(ctx.cfg, content)
        real_target, display = resolve_create_path(ctx, path)
        ctx.storage.write_text(real_target, content)
        sha = sha256_bytes(data)
        record_created_file(
            ctx.conn,
            session_id=ctx.session_id,
            path=display,
            sha256=sha,
            purpose=reason,
        )
        record_audit_entry(
            ctx.conn,
            session_id=ctx.session_id,
            action="create_file",
            status="applied",
            payload={"path": display, "purpose": reason, "sha256": sha},
        )
        return {"status": "applied", "path": display, "sha256": sha, "purpose": reason}
    except Exception as e:
        record_audit_entry(
            ctx.conn,
            session_id=ctx.session_id,
            action="create_file",
            status="failed",
            payload={"path": str(path), "purpose": reason, "error": str(e)},
        )
        raise


@helper("write")
def propose_edit(ctx: HelperContext, path: str, new_content: str, reason: str = "") -> dict:
    """Propose replacing an existing file's content; blocks until user approves or rejects."""
    try:
        data = check_content_size(ctx.cfg, new_content)
        real_target, display = resolve_modify_path(ctx, path)
    except Exception as e:
        record_audit_entry(
            ctx.conn,
            session_id=ctx.session_id,
            action="propose_edit",
            status="failed",
            payload={"path": str(path), "reason": reason, "error": str(e)},
        )
        raise

    old_text = real_target.read_text(encoding="utf-8", errors="replace")
    diff = unified_diff(old_text, new_content, display)
    payload = {
        "path": display,
        "reason": reason,
        "diff": diff,
        "new_bytes": len(data),
    }
    req, approved, note = ctx.approval_broker.request(ctx.session_id, "propose_edit", payload)
    if not approved:
        ctx.approval_broker.finalize(req.id, "rejected", {"decision_note": note})
        return {
            "status": "rejected",
            "approved": False,
            "approval_id": req.id,
            "path": display,
            "diff": diff,
            "message": "User rejected this edit. It was NOT applied.",
        }
    try:
        ctx.storage.write_text(real_target, new_content)
    except Exception as e:
        ctx.approval_broker.finalize(req.id, "failed", {"error": str(e)})
        raise
    ctx.approval_broker.finalize(req.id, "applied", {"decision_note": note})
    return {
        "status": "applied",
        "approved": True,
        "approval_id": req.id,
        "path": display,
        "diff": diff,
    }


@helper("write")
def propose_delete(ctx: HelperContext, path: str, reason: str = "") -> dict:
    """Propose deleting an existing file; blocks until user approves or rejects."""
    try:
        real_target, display = resolve_modify_path(ctx, path)
    except Exception as e:
        record_audit_entry(
            ctx.conn,
            session_id=ctx.session_id,
            action="propose_delete",
            status="failed",
            payload={"path": str(path), "reason": reason, "error": str(e)},
        )
        raise

    size = real_target.stat().st_size
    payload = {"path": display, "reason": reason, "size": size}
    req, approved, note = ctx.approval_broker.request(ctx.session_id, "propose_delete", payload)
    if not approved:
        ctx.approval_broker.finalize(req.id, "rejected", {"decision_note": note})
        return {
            "status": "rejected",
            "approved": False,
            "approval_id": req.id,
            "path": display,
            "message": "User rejected this deletion. The file was NOT deleted.",
        }
    try:
        real_target.unlink()
    except Exception as e:
        ctx.approval_broker.finalize(req.id, "failed", {"error": str(e)})
        raise
    ctx.approval_broker.finalize(req.id, "applied", {"decision_note": note})
    return {
        "status": "applied",
        "approved": True,
        "approval_id": req.id,
        "path": display,
    }


@helper("write")
def repo_edit(
    ctx: HelperContext,
    repo: str,
    path: str,
    new_content: str,
    message: str = "",
    branch: str | None = None,
) -> dict:
    """Edit a file in a local repository working tree (never commits or pushes in v1)."""
    try:
        acc = open_repo(ctx, repo)
        if acc.remote_cache or acc.spec.mode == "remote-read":
            raise PermissionError(f"repository {acc.name!r} is remote-read (read-only)")
        data = check_content_size(ctx.cfg, new_content)
        real_target, rel_p = resolve_repo_write_path(acc.root, path)
        current_branch, dirty, ahead = _inspect_repo_state(acc)
        if branch is not None and branch != current_branch:
            raise ValueError(
                f"v1 repo_edit only edits the current branch ({current_branch}); requested {branch!r}"
            )
    except Exception as e:
        record_audit_entry(
            ctx.conn,
            session_id=ctx.session_id,
            action="repo_edit",
            status="failed",
            payload={"repo": str(repo), "path": str(path), "message": message, "error": str(e)},
        )
        raise

    repo_key = (ctx.session_id, acc.name)
    if repo_key not in ctx.confirmed_repos:
        source = ctx.repos.source_of(acc.name)
        rule = ctx.cfg.rule_for(acc.topic, source)
        reasons: list[str] = []
        if ahead > 0 and not rule.git_edit_with_unpushed_commits:
            reasons.append(f"{ahead} unpushed commit(s)")
        if dirty and not rule.git_edit_with_dirty_tree:
            reasons.append("working tree has uncommitted changes")
        if reasons:
            req, approved, note = ctx.approval_broker.request(
                ctx.session_id,
                "repo_confirm",
                {
                    "repo": acc.name,
                    "branch": current_branch,
                    "path": rel_p,
                    "unpushed_commits": ahead,
                    "dirty": dirty,
                    "reasons": reasons,
                    "message": message,
                },
            )
            if not approved:
                ctx.approval_broker.finalize(req.id, "rejected", {"decision_note": note})
                return {
                    "status": "rejected",
                    "approved": False,
                    "approval_id": req.id,
                    "repo": acc.name,
                    "path": rel_p,
                    "message": f"User declined editing repo {acc.name!r} ({', '.join(reasons)}).",
                }
            ctx.approval_broker.finalize(req.id, "applied", {"decision_note": note})
        ctx.confirmed_repos.add(repo_key)

    existed = real_target.exists()
    old_text = real_target.read_text(encoding="utf-8", errors="replace") if existed else ""
    try:
        ctx.storage.write_text(real_target, new_content)
    except Exception as e:
        record_audit_entry(
            ctx.conn,
            session_id=ctx.session_id,
            action="repo_edit",
            status="failed",
            payload={"repo": acc.name, "path": rel_p, "message": message, "error": str(e)},
        )
        raise

    diff = unified_diff(old_text, new_content, f"{acc.name}/{rel_p}")
    if not existed:
        record_created_file(
            ctx.conn,
            session_id=ctx.session_id,
            path=f"{acc.name}/{rel_p}",
            sha256=sha256_bytes(data),
            purpose=message,
        )
    record_audit_entry(
        ctx.conn,
        session_id=ctx.session_id,
        action="repo_edit",
        status="applied",
        payload={
            "repo": acc.name,
            "path": rel_p,
            "branch": current_branch,
            "message": message,
            "diff": diff,
            "unpushed_commits": ahead,
            "dirty": dirty,
        },
    )
    _maybe_commit_v2(acc, rel_p, message)
    return {
        "status": "applied",
        "repo": acc.name,
        "branch": current_branch,
        "path": rel_p,
        "diff": diff,
        "committed": False,
    }
