import json
import subprocess
import threading
from pathlib import Path

import pytest
import yaml

from brain.agent import AgentLoop, AgentTask, Conversation
from brain.config import BrainConfig
from brain.config.schema import ProfileConfig
from brain.helpers import HelperContext, PathNotAllowed, call
from brain.index import Scanner, connect
from brain.models import FakeAdapter, ModelRouter
from brain.sessions import create_session
from brain.writes import ApprovalBroker, session_write_report


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def _make_git_pair(tmp_path: Path):
    """Create a bare remote and a local clone tracking origin/main."""
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    local = tmp_path / "local_repo"
    subprocess.run(["git", "clone", str(remote), str(local)], check=True, capture_output=True)
    _git(local, "config", "user.email", "dev@example.com")
    _git(local, "config", "user.name", "Dev")
    (local / "app.py").write_text("x = 1\n")
    _git(local, "add", "app.py")
    _git(local, "commit", "-m", "init")
    _git(local, "push", "-u", "origin", "HEAD")
    return local, remote


def test_create_file_in_brain_and_allowed_dirs_with_session_report(tree, tmp_path):
    extra_dir = tmp_path / "extra_out"
    extra_dir.mkdir()
    cfg = BrainConfig(
        drive_root=tree,
        db_path=tmp_path / "db/b.db",
        writes={"allowed_dirs": [extra_dir]},
        models={"profiles": {"m": ProfileConfig(adapter="fake")}, "roles": {"reasoner": "m"}},
    )
    conn = connect(cfg.db_path)
    sess = create_session(conn, action="ask", topic="scuola/ml")
    hctx = HelperContext(cfg, conn, session_id=sess.id)

    # Run inside an actual AgentLoop with allowed_helpers="all"
    script = [
        '```python run\nprint(create_file("_brain/notes/summary.md", "# Summary\\nHello", "save summary"))\n```',
        "Created `_brain/notes/summary.md`.",
    ]
    router = ModelRouter(cfg, conn)
    router.register_adapter("m", FakeAdapter(script))
    loop = AgentLoop(router, hctx)
    res = loop.ask(
        Conversation(),
        "Write a summary file.",
        AgentTask(topic="scuola/ml", session_id=sess.id, allowed_helpers="all", include_writes=True),
    )

    assert res.stop_reason == "final"
    assert (cfg.service_dir / "notes/summary.md").read_text() == "# Summary\nHello"
    assert res.write_report is not None
    assert len(res.write_report.created_files) == 1
    cf = res.write_report.created_files[0]
    assert cf["path"] == "_brain/notes/summary.md"
    assert cf["purpose"] == "save summary"
    md = res.write_report.format_markdown()
    assert "_brain/notes/summary.md" in md and "save summary" in md

    # Also allowed inside configured writes.allowed_dirs
    out = call(hctx, "create_file", [str(extra_dir / "ok.txt"), "data", "extra dir"])
    assert out["status"] == "applied"
    assert (extra_dir / "ok.txt").read_text() == "data"

    # Existing file cannot be overwritten with create_file
    with pytest.raises(FileExistsError):
        call(hctx, "create_file", ["_brain/notes/summary.md", "overwrite", "nope"])


def test_path_safety_rejects_drive_sources_traversal_symlinks_and_oversize(tree, tmp_path):
    cfg = BrainConfig(
        drive_root=tree,
        db_path=tmp_path / "db/b.db",
        writes={"max_file_bytes": 50},
    )
    conn = connect(cfg.db_path)
    sess = create_session(conn)
    ctx = HelperContext(cfg, conn, session_id=sess.id)

    # Drive source folders (not in writes.allowed_dirs) rejected for create_file
    for bad in [
        "obsidian/scuola/ml/new.md",
        "drive/scuola/ml/new.md",
        "tablet/scuola/ml/new.md",
        "_brain/../../outside.txt",
        "../outside.txt",
        str(tmp_path / "outside.txt"),
    ]:
        with pytest.raises(PathNotAllowed):
            call(ctx, "create_file", [bad, "hello", "test"])

    # Symlink escape inside _brain rejected
    outside = tmp_path / "secret_outside"
    outside.mkdir()
    (cfg.service_dir).mkdir(parents=True, exist_ok=True)
    (cfg.service_dir / "escape").symlink_to(outside)
    with pytest.raises(PathNotAllowed):
        call(ctx, "create_file", ["_brain/escape/pwn.txt", "x", "symlink"])

    # Traversal / outside path rejected for propose_edit & propose_delete
    (tmp_path / "outside.txt").write_text("secret")
    with pytest.raises(PathNotAllowed):
        call(ctx, "propose_edit", [str(tmp_path / "outside.txt"), "new", "nope"])
    with pytest.raises(PathNotAllowed):
        call(ctx, "propose_delete", ["../../outside.txt", "nope"])

    # Size limit enforced
    with pytest.raises(ValueError, match="max_file_bytes"):
        call(ctx, "create_file", ["_brain/big.txt", "a" * 100, "too big"])

    # Failures are audited in approvals
    statuses = [r["status"] for r in conn.execute("SELECT status FROM approvals WHERE session_id=?", (sess.id,))]
    assert statuses and all(s == "failed" for s in statuses)


def test_propose_edit_and_delete_block_approve_and_reject(tree, tmp_path):
    cfg = BrainConfig(drive_root=tree, db_path=tmp_path / "db/b.db")
    conn = connect(cfg.db_path)
    sess = create_session(conn)

    target = tree / "obsidian/scuola/ml/reti.md"
    original = target.read_text()

    # 1. Blocking approval via background thread + ApprovalBroker.decide(..., True)
    seen_events: list[dict] = []
    ev_ready = threading.Event()

    def on_ev(ev: dict) -> None:
        seen_events.append(ev)
        ev_ready.set()

    broker = ApprovalBroker(conn, on_event=on_ev, timeout_s=5.0)
    ctx = HelperContext(cfg, conn, session_id=sess.id, approval_broker=broker)

    result_box: dict = {}

    def worker():
        result_box["res"] = call(ctx, "propose_edit", ["obsidian/scuola/ml/reti.md", "Updated notes.", "fix typo"])

    t = threading.Thread(target=worker)
    t.start()
    assert ev_ready.wait(timeout=2.0)

    # Verify it is pending in DB while blocked
    ap_id = seen_events[0]["approval_id"]
    row_pending = conn.execute("SELECT status, payload_json FROM approvals WHERE id=?", (ap_id,)).fetchone()
    assert row_pending["status"] == "pending"
    assert "-Le reti neurali" in json.loads(row_pending["payload_json"])["diff"]
    assert target.read_text() == original  # not applied yet!

    assert broker.decide(ap_id, True, "looks good") is True
    t.join(timeout=2.0)

    assert result_box["res"]["status"] == "applied"
    assert target.read_text() == "Updated notes."
    assert conn.execute("SELECT status FROM approvals WHERE id=?", (ap_id,)).fetchone()["status"] == "applied"

    # 2. Rejecting propose_edit does NOT modify file and tells caller
    reject_broker = ApprovalBroker(conn, decider=lambda req: False)
    ctx_rej = HelperContext(cfg, conn, session_id=sess.id, approval_broker=reject_broker)
    rej = call(ctx_rej, "propose_edit", ["obsidian/scuola/ml/reti.md", "Should not land.", "bad idea"])
    assert rej["status"] == "rejected"
    assert rej["approved"] is False
    assert target.read_text() == "Updated notes."

    # 3. propose_delete: reject keeps file, approve deletes file
    del_rej = call(ctx_rej, "propose_delete", ["obsidian/scuola/ml/reti.md", "cleanup"])
    assert del_rej["status"] == "rejected"
    assert target.is_file()

    approve_broker = ApprovalBroker(conn, decider=lambda req: True)
    ctx_ok = HelperContext(cfg, conn, session_id=sess.id, approval_broker=approve_broker)
    del_ok = call(ctx_ok, "propose_delete", ["obsidian/scuola/ml/reti.md", "cleanup"])
    assert del_ok["status"] == "applied"
    assert not target.exists()


@pytest.mark.parametrize(
    "unpushed,dirty,cfg_unpushed,cfg_dirty,expect_prompt",
    [
        (False, False, True, False, False),   # clean -> free
        (True, False, True, False, False),    # unpushed + allow=True -> free
        (True, False, False, False, True),    # unpushed + allow=False -> ask
        (False, True, True, False, True),     # dirty + allow=False -> ask
        (False, True, True, True, False),     # dirty + allow=True -> free
        (True, True, False, False, True),     # both + both disallow -> ask
        (True, True, True, True, False),      # both + both allow -> free
    ],
)
def test_repo_edit_git_settings_matrix(
    tmp_path, unpushed, dirty, cfg_unpushed, cfg_dirty, expect_prompt
):
    drive = tmp_path / "Drive"
    (drive / "drive/lavoro/acme").mkdir(parents=True)
    local_repo, _ = _make_git_pair(tmp_path)
    (drive / "drive/lavoro/acme/repos.yaml").write_text(
        yaml.safe_dump({"repos": [{"name": "acme-app", "local_path": str(local_repo), "mode": "local"}]})
    )

    if unpushed:
        (local_repo / "other.py").write_text("y = 2\n")
        _git(local_repo, "add", "other.py")
        _git(local_repo, "commit", "-m", "unpushed commit")
    if dirty:
        (local_repo / "dirty.txt").write_text("uncommitted")

    head_before = _git(local_repo, "rev-parse", "HEAD")

    cfg = BrainConfig(
        drive_root=drive,
        db_path=tmp_path / "db/b.db",
        folder_rules={
            "lavoro/acme": {
                "git": {
                    "edit_with_unpushed_commits": cfg_unpushed,
                    "edit_with_dirty_tree": cfg_dirty,
                }
            }
        },
    )
    conn = connect(cfg.db_path)
    sess = create_session(conn)

    prompts: list = []

    def decider(req):
        prompts.append(req)
        return True

    broker = ApprovalBroker(conn, decider=decider)
    ctx = HelperContext(cfg, conn, session_id=sess.id, approval_broker=broker)

    res = call(ctx, "repo_edit", ["acme-app", "app.py", "x = 42\n", "update x"])
    assert res["status"] == "applied"
    assert res["committed"] is False
    assert (local_repo / "app.py").read_text() == "x = 42\n"
    assert _git(local_repo, "rev-parse", "HEAD") == head_before  # never auto-committed
    assert "+x = 42" in res["diff"]

    if expect_prompt:
        assert len(prompts) == 1
        assert prompts[0].action == "repo_confirm"
    else:
        assert len(prompts) == 0

    # Second edit in the same session does NOT re-ask
    res2 = call(ctx, "repo_edit", ["acme-app", "app.py", "x = 99\n", "second edit"])
    assert res2["status"] == "applied"
    assert len(prompts) == (1 if expect_prompt else 0)

    # Session report includes the repo diffs
    rep = session_write_report(conn, sess.id)
    assert len(rep.repo_edits) == 2
    assert "+x = 99" in rep.format_markdown()


def test_repo_edit_rejection_remote_readonly_and_git_safety(tmp_path):
    drive = tmp_path / "Drive"
    (drive / "drive/lavoro/acme").mkdir(parents=True)
    local_repo, bare_remote = _make_git_pair(tmp_path)
    (local_repo / "dirty.txt").write_text("dirty")

    (drive / "drive/lavoro/acme/repos.yaml").write_text(
        yaml.safe_dump({
            "repos": [
                {"name": "acme-app", "local_path": str(local_repo), "mode": "local"},
                {"name": "remote-only", "local_path": str(tmp_path / "nope"), "remote": f"file://{bare_remote}", "mode": "remote-read"},
            ]
        })
    )

    cfg = BrainConfig(
        drive_root=drive,
        db_path=tmp_path / "db/b.db",
        helpers={"repo_cache_dir": tmp_path / "cache"},
    )
    conn = connect(cfg.db_path)
    sess = create_session(conn)
    ctx = HelperContext(
        cfg, conn, session_id=sess.id, approval_broker=ApprovalBroker(conn, decider=lambda req: False)
    )

    # Dirty tree rejected -> file untouched
    rej = call(ctx, "repo_edit", ["acme-app", "app.py", "x = 0\n", "msg"])
    assert rej["status"] == "rejected"
    assert (local_repo / "app.py").read_text() == "x = 1\n"

    # Remote-read repo rejected
    with pytest.raises(PermissionError, match="remote-read"):
        call(ctx, "repo_edit", ["remote-only", "app.py", "x = 0\n", "msg"])

    # Path traversal and .git write inside repo rejected
    with pytest.raises(PathNotAllowed):
        call(ctx, "repo_edit", ["acme-app", "../escape.py", "x", "msg"])
    with pytest.raises(PathNotAllowed):
        call(ctx, "repo_edit", ["acme-app", ".git/hooks/pre-commit", "x", "msg"])
