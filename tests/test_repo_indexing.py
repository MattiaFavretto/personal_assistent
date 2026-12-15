import subprocess
from pathlib import Path

import yaml

from brain.config import BrainConfig
from brain.config.schema import ProfileConfig
from brain.helpers import HelperContext, call
from brain.index import connect
from brain.indexing import IndexingPipeline, index_repos, parse_frontmatter, repo_index_path
from brain.models import FakeAdapter, ModelRouter


def _git(cwd: Path, *args: str) -> str:
    r = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return r.stdout.strip()


def _init_repo(path: Path, filename: str = "app.py", content: str = "print('hello')\n") -> str:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init")
    _git(path, "config", "user.email", "test@example.com")
    _git(path, "config", "user.name", "Test")
    (path / "README.md").write_text("# Demo Repo\n\nA sample Python app.\n")
    (path / filename).write_text(content)
    _git(path, "add", ".")
    _git(path, "commit", "-m", "initial commit")
    return _git(path, "rev-parse", "HEAD")


def test_repo_summary_local_and_remote_incremental_by_commit(tmp_path):
    drive = tmp_path / "Drive"
    (drive / "drive/lavoro/acme").mkdir(parents=True)

    # Local repo
    local_repo = tmp_path / "repos/local_app"
    sha1 = _init_repo(local_repo)

    # Bare remote repo (clonable via file:// without network)
    work = tmp_path / "remote_work"
    _init_repo(work, "main.py", "def run(): pass\n")
    bare_remote = tmp_path / "remote_bare.git"
    subprocess.run(["git", "clone", "--bare", str(work), str(bare_remote)], check=True, capture_output=True)
    remote_sha1 = _git(bare_remote, "rev-parse", "HEAD")

    (drive / "drive/lavoro/acme/repos.yaml").write_text(
        yaml.safe_dump({
            "repos": [
                {"name": "local-app", "local_path": str(local_repo), "mode": "local"},
                {
                    "name": "remote-app",
                    "local_path": str(tmp_path / "missing_local"),
                    "remote": f"file://{bare_remote}",
                    "mode": "remote-read",
                },
            ]
        })
    )

    calls: list[str] = []

    def responder(messages):
        txt = messages[-1].content
        name = txt.splitlines()[0]
        calls.append(name)
        return (
            f"## Purpose\nSummary for {name}.\n\n"
            "## Stack\nPython.\n\n"
            "## Structure\nFlat.\n\n"
            "## Entry Points\napp.py.\n\n"
            "## How to Run\npython app.py.\n\n"
            "## Notable Modules\napp.py."
        )

    cfg = BrainConfig(
        drive_root=drive,
        db_path=tmp_path / "db/b.db",
        helpers={"repo_cache_dir": tmp_path / "cache", "repo_fetch_ttl_s": 0},
        models={
            "profiles": {"idx": ProfileConfig(adapter="fake")},
            "roles": {"indexer": "idx"},
        },
    )
    conn = connect(cfg.db_path)
    router = ModelRouter(cfg, conn)
    router.register_adapter("idx", FakeAdapter([responder] * 20))

    # First run indexes both repos
    res1 = index_repos(cfg, conn, router)
    assert res1.errors == []
    assert res1.repos_indexed == 2
    assert len(calls) == 2

    local_md = repo_index_path(cfg, "drive", "lavoro/acme", "local-app")
    remote_md = repo_index_path(cfg, "drive", "lavoro/acme", "remote-app")
    assert local_md.is_file() and remote_md.is_file()

    fm_local, body_local = parse_frontmatter(local_md.read_text())
    assert fm_local["last_commit"] == sha1
    assert fm_local["mode"] == "local"
    assert "## Purpose" in body_local

    fm_remote, _ = parse_frontmatter(remote_md.read_text())
    assert fm_remote["last_commit"] == remote_sha1
    assert fm_remote["mode"] == "remote-read"

    # DB repos table & repo_info helper see the summary
    hctx = HelperContext(cfg, conn)
    info = call(hctx, "repo_info", ["local-app"])
    assert "Summary for Repository: local-app" in info["summary"]

    # Second run with same commits -> 0 model calls!
    calls.clear()
    res2 = index_repos(cfg, conn, router)
    assert res2.errors == []
    assert res2.repos_indexed == 0
    assert res2.skipped_up_to_date == 2
    assert calls == []

    # Advance commit on local_app only -> ONLY local-app regenerates!
    (local_repo / "app.py").write_text("print('v2')\n")
    _git(local_repo, "add", "app.py")
    _git(local_repo, "commit", "-m", "v2")
    sha2 = _git(local_repo, "rev-parse", "HEAD")

    calls.clear()
    res3 = index_repos(cfg, conn, router)
    assert res3.errors == []
    assert res3.repos_indexed == 1
    assert res3.skipped_up_to_date == 1
    assert calls == ["Repository: local-app"]
    assert parse_frontmatter(local_md.read_text())[0]["last_commit"] == sha2


def test_repo_failure_does_not_abort_pipeline(tree, tmp_path):
    local_repo = tmp_path / "good_repo"
    _init_repo(local_repo)
    (tree / "drive/lavoro/acme/repos.yaml").write_text(
        yaml.safe_dump({
            "repos": [
                {"name": "bad-repo", "local_path": str(tmp_path / "nope"), "remote": "file:///nonexistent/repo.git"},
                {"name": "good-repo", "local_path": str(local_repo), "mode": "local"},
            ]
        })
    )
    cfg = BrainConfig(
        drive_root=tree,
        db_path=tmp_path / "db/b.db",
        helpers={"repo_cache_dir": tmp_path / "cache"},
        models={
            "profiles": {"idx": ProfileConfig(adapter="fake")},
            "roles": {"indexer": "idx"},
        },
    )
    conn = connect(cfg.db_path)
    router = ModelRouter(cfg, conn)
    router.register_adapter("idx", FakeAdapter(['{"purpose": "Ok.", "keywords": [], "files": {}}'] * 20))
    rep = IndexingPipeline(cfg, conn, router).init(run_ocr_step=False)

    assert len(rep.errors) == 1
    assert "bad-repo" in rep.errors[0]
    assert rep.repos_indexed == 1
    assert repo_index_path(cfg, "drive", "lavoro/acme", "good-repo").is_file()
    assert rep.folders_indexed > 0
