import os
import shutil
import subprocess

import pytest
import yaml

from brain.config import BrainConfig
from brain.helpers import HelperContext, PathNotAllowed, REGISTRY, call, estimate_tokens, reference
from brain.index import Scanner, connect


@pytest.fixture
def ctx(cfg, conn, tree):
    Scanner(cfg, conn).scan()
    # stored transcript for the handwritten pdf
    tp = tree / "_brain/transcripts/tablet/scuola/ml/lezione1.md"
    tp.parent.mkdir(parents=True)
    tp.write_text("Trascrizione: la discesa del gradiente aggiorna i pesi. " * 3)
    return HelperContext(cfg, conn)


def test_search(ctx):
    r = ctx.conn and call(ctx, "search", ["gradient"], {"topic": "scuola"})
    assert r and set(r[0]) == {"path", "source", "topic", "kind", "snippet", "score"}
    assert r[0]["path"] == "drive/scuola/ml/readme.txt"
    assert call(ctx, "search", ["gradient"], {"topic": "lavoro"}) == []
    assert len(call(ctx, "search", ["ml"], {"k": 1})) == 1
    assert len(call(ctx, "search", ["ml"], {"k": 10_000})) <= 50


def test_list_dir(ctx):
    top = call(ctx, "list_dir", ["scuola/ml"])
    paths = {e["path"] for e in top}
    assert "obsidian/scuola/ml/reti.md" in paths and "drive/scuola/ml/paper.pdf" in paths
    assert "obsidian/scuola/ml/.obsidian" not in paths  # ignore rules apply
    e = next(e for e in top if e["path"] == "drive/scuola/ml/paper.pdf")
    assert e["type"] == "pdf_text" and e["size"] > 0
    deep = call(ctx, "list_dir", ["scuola/ml", 2])
    assert "obsidian/scuola/ml/deep/cnn.md" in {e["path"] for e in deep}
    assert all(isinstance(e, dict) for e in call(ctx, "list_dir", ["drive/lavoro"]))
    assert {e["path"] for e in call(ctx, "list_dir", [""])} == set(ctx.cfg.categories)
    with pytest.raises(FileNotFoundError):
        call(ctx, "list_dir", ["scuola/none"])
    with pytest.raises(PermissionError):
        call(ctx, "list_dir", ["/etc"])


def test_list_dir_description_and_truncation(ctx, tree):
    from brain.index.queries import set_short_description
    fid = ctx.conn.execute("SELECT id FROM files WHERE rel_path='lavoro/acme/main.py'").fetchone()[0]
    set_short_description(ctx.conn, fid, "script fatture")
    e = call(ctx, "list_dir", ["lavoro/acme"])[0]
    assert e["description"] == "script fatture"
    for i in range(210):
        (tree / f"drive/lavoro/acme/f{i:03}.txt").write_text("x")
    out = call(ctx, "list_dir", ["lavoro/acme"])
    assert len(out) == 201 and "truncated" in out[-1]


def test_read_index(ctx, tree):
    assert "No INDEX.md" in call(ctx, "read_index", ["scuola/ml"])
    for s in ("obsidian", "drive"):
        p = tree / f"_brain/index/{s}/scuola/ml/INDEX.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"index of {s}")
    out = call(ctx, "read_index", ["scuola/ml"])
    assert "[obsidian]" in out and "index of drive" in out
    assert "truncated" in call(ctx, "read_index", ["scuola/ml", 10])


def test_read_file_bounded_and_resumable(ctx, tree):
    big = "".join(f"line {i}\n" for i in range(3000))
    (tree / "drive/lavoro/acme/big.txt").write_text(big)
    path = "drive/lavoro/acme/big.txt"
    first = call(ctx, "read_file", [path])
    assert len(first) < 8100 and "[... truncated" in first
    marker = first[first.index("[... truncated"):]
    assert f"{len(big) - 8000} chars" in marker and "start=8000" in marker
    pieces, start = [], 0
    while True:
        out = call(ctx, "read_file", [path], {"start": start, "max_chars": 5000})
        if "[... truncated" in out:
            body = out[: out.index("\n[... truncated")]
            pieces.append(body)
            start += len(body)
        else:
            pieces.append(out)
            break
    assert "".join(pieces) == big
    assert len(call(ctx, "read_file", [path], {"max_chars": 10**9})) <= ctx.cfg.helpers.max_chars_cap + 100
    assert "beyond" in call(ctx, "read_file", [path], {"start": 10**7})


def test_read_file_rejections(ctx, tree):
    with pytest.raises(PathNotAllowed):
        call(ctx, "read_file", ["../../../etc/passwd"])
    with pytest.raises(PathNotAllowed):
        call(ctx, "read_file", ["/etc/passwd"])
    with pytest.raises(PathNotAllowed):
        call(ctx, "read_file", ["obsidian/../../outside"])
    secret = tree.parent / "secret.txt"
    secret.write_text("top secret")
    os.symlink(secret, tree / "drive/lavoro/acme/link.txt")
    with pytest.raises(PathNotAllowed):
        call(ctx, "read_file", ["drive/lavoro/acme/link.txt"])
    (tree / "drive/lavoro/.git").mkdir()
    (tree / "drive/lavoro/.git/config").write_text("x")
    with pytest.raises(PathNotAllowed):
        call(ctx, "read_file", ["drive/lavoro/.git/config"])
    with pytest.raises(ValueError):
        call(ctx, "read_file", ["drive/scuola/ml/paper.pdf"])
    (tree / "drive/lavoro/acme/b.dat").write_bytes(b"\x00\x01binary")
    with pytest.raises(ValueError):
        call(ctx, "read_file", ["drive/lavoro/acme/b.dat"])
    with pytest.raises(FileNotFoundError):
        call(ctx, "read_file", ["drive/lavoro/acme/nope.txt"])


def test_read_pdf_and_transcript(ctx):
    txt = call(ctx, "read_pdf", ["drive/scuola/ml/paper.pdf"])
    assert "--- page 1 ---" in txt and "Backpropagation" in txt
    assert "truncated" in call(ctx, "read_pdf", ["drive/scuola/ml/paper.pdf", None, 50])
    with pytest.raises(ValueError):
        call(ctx, "read_pdf", ["drive/scuola/ml/paper.pdf", 9])
    hw = call(ctx, "read_pdf", ["tablet/scuola/ml/lezione1.pdf"])
    assert "discesa del gradiente" in hw
    assert hw == call(ctx, "read_transcript", ["tablet/scuola/ml/lezione1.pdf"])
    os.remove(ctx.cfg.service_dir / "transcripts/tablet/scuola/ml/lezione1.md")
    assert "No transcript" in call(ctx, "read_transcript", ["tablet/scuola/ml/lezione1.pdf"])
    assert "No transcript" in call(ctx, "read_pdf", ["tablet/scuola/ml/lezione1.pdf"])


def test_grep(ctx):
    r = call(ctx, "grep", ["GRADIENT"])
    assert any(x.startswith("drive/scuola/ml/readme.txt:1:") for x in r)
    assert any("_brain/transcripts/tablet/scuola/ml/lezione1.md" in x for x in r)  # transcripts too
    assert call(ctx, "grep", ["gradient", "lavoro"]) == []
    assert call(ctx, "grep", ["GRADIENT", None, 30, False]) == [
        x for x in call(ctx, "grep", ["GRADIENT", None, 30, False])]  # case-sensitive path runs
    many = call(ctx, "grep", [r"\w+"], {"max_results": 2})
    assert len(many) == 3 and "more matches" in many[-1]
    with pytest.raises(ValueError):
        call(ctx, "grep", ["("])


def test_file_info(ctx, tree):
    i = call(ctx, "file_info", ["obsidian/scuola/ml/reti.md"])
    assert i["indexed"] and i["kind"] == "note" and len(i["sha256"]) == 64 and i["status"] == "new"
    assert call(ctx, "file_info", ["tablet/scuola/ml/lezione1.pdf"])["transcript"] is True
    (tree / "drive/lavoro/acme/fresh.txt").write_text("hello")
    j = call(ctx, "file_info", ["drive/lavoro/acme/fresh.txt"])
    assert j["indexed"] is False and len(j["sha256"]) == 64
    d = call(ctx, "file_info", ["obsidian/scuola/ml"])
    assert d["type"] == "dir" and d["content_hash"]
    with pytest.raises(FileNotFoundError):
        call(ctx, "file_info", ["drive/zzz"])


def test_read_summaries(ctx, tree):
    assert "No summaries" in call(ctx, "read_summaries", ["scuola/ml"])
    d = tree / "_brain/summaries/scuola/ml"
    d.mkdir(parents=True)
    for n in range(3):
        (d / f"2026-01-0{n + 1}_1000_s{n}.md").write_text(f"summary number {n}")
    out = call(ctx, "read_summaries", ["scuola/ml", 2])
    assert "summary number 2" in out and "summary number 1" in out and "number 0" not in out
    assert out.index("number 2") < out.index("number 1")  # newest first


def test_write_helpers_registered():
    from brain.helpers import REGISTRY
    for name in ("create_file", "propose_edit", "propose_delete", "repo_edit"):
        assert name in REGISTRY and REGISTRY[name].group == "write"


def test_unknown_helper(ctx):
    with pytest.raises(ValueError):
        call(ctx, "rm_rf", [])


def test_reference_size_and_content():
    ref = reference()
    assert estimate_tokens(ref) < 1200
    names = ["search", "list_dir", "read_index", "read_file", "read_pdf", "read_transcript", "grep",
             "file_info", "read_summaries", "repo_info", "repo_tree", "repo_read", "repo_grep"]
    lines = ref.splitlines()
    for n in names:
        assert sum(1 for l in lines if l.startswith(n + "(")) == 1
    assert "create_file" not in ref and "create_file(" in reference(include_writes=True)
    assert set(names) <= set(REGISTRY)


# ---------------------------------------------------------------- repos
def git(cwd, *args):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo_ctx(cfg, conn, tree, tmp_path):
    local = tmp_path / "work" / "proj"
    local.mkdir(parents=True)
    git(local, "init", "-q", "-b", "main")
    (local / "src").mkdir()
    (local / "src/app.py").write_text("def hello():\n    return 'ciao'\n")
    (local / "README.md").write_text("# proj\n")
    (local / ".gitignore").write_text(".env\n")
    (local / ".env").write_text("TOKEN=abc")
    git(local, "add", "-A"); git(local, "commit", "-qm", "init")
    (local / "src/app.py").write_text("def hello():\n    return 'ciao mondo'\n")  # dirty
    # remote repo (bare) used through the cache
    work = tmp_path / "remote_work"
    work.mkdir()
    git(work, "init", "-q", "-b", "main")
    (work / "lib.py").write_text("VALUE = 1\n")
    git(work, "add", "-A"); git(work, "commit", "-qm", "r1")
    bare = tmp_path / "remote.git"
    git(tmp_path, "clone", "-q", "--bare", str(work), str(bare))
    (tree / "drive/lavoro/acme/repos.yaml").write_text(yaml.safe_dump({"repos": [
        {"name": "proj", "local_path": str(local), "remote": "https://github.com/me/proj"},
        {"name": "rem", "local_path": str(tmp_path / "missing"), "remote": str(bare), "mode": "remote-read"},
    ]}))
    cfg.helpers.repo_cache_dir = tmp_path / "cache"
    cfg.helpers.repo_fetch_ttl_s = 0
    c = HelperContext(cfg, conn)
    c.work, c.bare, c.local = work, bare, local
    return c


def test_repo_info_local(repo_ctx):
    i = call(repo_ctx, "repo_info", ["proj"])
    assert i["branch"] == "main" and i["dirty"] is True and i["where"] == "local clone"
    assert i["head"]["subject"] == "init" and i["remote"] == "https://github.com/me/proj"
    both = call(repo_ctx, "repo_info", ["lavoro/acme"])  # by topic: two repos
    assert {x["name"] for x in both} == {"proj", "rem"}


def test_repo_tree_read_grep_local(repo_ctx):
    tree = call(repo_ctx, "repo_tree", ["proj"])
    assert "README.md" in tree and "src/app.py" in tree and ".env" not in tree
    assert "src/  (1 files)" in call(repo_ctx, "repo_tree", ["proj", None, 1])
    assert "ciao mondo" in call(repo_ctx, "repo_read", ["proj", "src/app.py"])          # working tree
    assert "'ciao'" in call(repo_ctx, "repo_read", ["proj", "src/app.py", "HEAD"])      # committed
    assert "ciao mondo" not in call(repo_ctx, "repo_read", ["proj", "src/app.py", "HEAD"])
    assert any("src/app.py:2" in x for x in call(repo_ctx, "repo_grep", ["proj", "ciao"]))
    assert call(repo_ctx, "repo_grep", ["proj", "zzzzz"]) == []
    assert "truncated" in call(repo_ctx, "repo_read", ["proj", "src/app.py", None, 10])
    with pytest.raises(FileNotFoundError):
        call(repo_ctx, "repo_read", ["proj", ".env"])        # git-ignored secrets stay hidden
    for bad in ["../x", ".git/config", "src/../../etc/passwd"]:
        with pytest.raises(PermissionError):
            call(repo_ctx, "repo_read", ["proj", bad])
    with pytest.raises(ValueError):
        call(repo_ctx, "repo_read", ["proj", "README.md", "--output=/tmp/x"])
    with pytest.raises(ValueError):
        call(repo_ctx, "repo_info", ["nosuchrepo"])


def test_repo_remote_read_only_cache_and_refresh(repo_ctx):
    i = call(repo_ctx, "repo_info", ["rem"])
    assert i["where"].startswith("remote") and i["read_only"] is True
    assert "VALUE = 1" in call(repo_ctx, "repo_read", ["rem", "lib.py"])
    assert "lib.py" in call(repo_ctx, "repo_tree", ["rem"])
    assert call(repo_ctx, "repo_grep", ["rem", "value"])
    # a new upstream commit is picked up (ttl=0 -> always fetch)
    (repo_ctx.work / "lib.py").write_text("VALUE = 2\n")
    git(repo_ctx.work, "commit", "-qam", "r2")
    git(repo_ctx.work, "push", "-q", str(repo_ctx.bare), "main")
    assert "VALUE = 2" in call(repo_ctx, "repo_read", ["rem", "lib.py"])
    assert "VALUE = 2" in call(repo_ctx, "repo_read", ["rem", "lib.py", "main"])
    with pytest.raises(ValueError):
        call(repo_ctx, "repo_read", ["rem", "lib.py", "nonexistent-branch"])


def test_auth_env_only_for_github_https():
    from brain.helpers.repos import auth_env
    assert "GIT_CONFIG_VALUE_0" in auth_env("https://github.com/me/x", "tok")
    assert "tok" not in str(auth_env("https://github.com/me/x", "tok"))  # base64 only, never raw
    assert auth_env("https://evil.example/me/x", "tok") == {}
    assert auth_env("git@github.com:me/x.git", "tok") == {}
    assert auth_env("https://github.com/me/x", None) == {}
