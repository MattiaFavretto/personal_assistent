"""Repo helpers: local clones are read in place; remote repos are read through a
host-side shallow clone cache (outside Drive), fetched with the GitHub token.
The sandboxed code never sees the token or touches the network."""
from __future__ import annotations

import base64
import hashlib
import os
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from brain.credentials import get_secret, scrub
from brain.fs.repos import RepoSpec, find_repo_files, load_repos_file, RepoError

from .context import HelperContext, window
from .registry import helper

SAFE_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/@{}~^\-]*$")
MAX_TREE_LINES = 300


class GitError(RuntimeError):
    pass


class Git:
    """Minimal read-only git runner (no shell, bounded output, timeout)."""

    def __init__(self, cwd: Path, timeout: float, env: dict | None = None, secrets: tuple = ()):
        self.cwd, self.timeout, self.extra_env, self.secrets = cwd, timeout, env or {}, secrets

    def run(self, *args: str, max_bytes: int = 2_000_000) -> tuple[int, bytes, str]:
        cmd = ["git", "-c", "core.quotepath=off", "-c", "protocol.ext.allow=never", *args]
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0", **self.extra_env}
        with tempfile.TemporaryFile() as errf:
            try:
                proc = subprocess.Popen(cmd, cwd=self.cwd, env=env, stdout=subprocess.PIPE, stderr=errf)
            except FileNotFoundError:
                raise GitError("git is not installed") from None
            timed_out = threading.Event()

            def _kill() -> None:
                timed_out.set()
                proc.kill()

            timer = threading.Timer(self.timeout, _kill)
            timer.start()
            try:
                out = proc.stdout.read(max_bytes + 1)
                if len(out) > max_bytes:
                    proc.kill()
                    out = out[:max_bytes]
                proc.wait()
            finally:
                timer.cancel()
                proc.stdout.close()
            errf.seek(0)
            err = scrub(errf.read(20000).decode("utf-8", "replace"), list(self.secrets))
            if timed_out.is_set():
                raise GitError(f"git {args[0]} timed out after {self.timeout:.0f}s")
        return proc.returncode, out, err

    def out(self, *args: str, max_bytes: int = 2_000_000) -> str:
        rc, out, err = self.run(*args, max_bytes=max_bytes)
        if rc != 0:
            raise GitError(f"git {args[0]} failed: {err.strip() or f'exit {rc}'}")
        return out.decode("utf-8", "replace")


def auth_env(remote: str, token: str | None) -> dict:
    """Pass the token to git via env config (not argv), only for https://github.com."""
    u = urlparse(remote)
    if token and u.scheme == "https" and u.hostname == "github.com":
        b64 = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        return {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
                "GIT_CONFIG_VALUE_0": f"Authorization: basic {b64}"}
    return {}


class RepoRegistry:
    """repos.yaml entries found under the sources (cached by file mtimes)."""

    def __init__(self, ctx: HelperContext):
        self.ctx = ctx
        self._key: tuple | None = None
        self._items: list[tuple[str, RepoSpec]] = []
        self._sources: dict[str, str] = {}

    def all(self) -> list[tuple[str, RepoSpec]]:
        cfg = self.ctx.cfg
        files: list[tuple[str, Path]] = []
        for s in cfg.sources:
            for f in find_repo_files(cfg.drive_root / s, cfg.rule_for("", s).ignore):
                files.append((s, f))
        key = tuple((str(f), f.stat().st_mtime_ns) for _, f in files)
        if key != self._key:
            items: list[tuple[str, RepoSpec]] = []
            sources: dict[str, str] = {}
            seen: set[str] = set()
            for s, f in files:
                loc = self.ctx.resolver.path_to_topic(f.parent)
                topic = loc[1] if loc else ""
                try:
                    specs = load_repos_file(f)
                except RepoError:
                    continue
                for spec in specs:
                    if spec.name not in seen:
                        seen.add(spec.name)
                        items.append((topic, spec))
                        sources[spec.name] = s
            self._key, self._items, self._sources = key, items, sources
        return self._items

    def source_of(self, repo_name: str) -> str | None:
        self.all()
        return self._sources.get(repo_name)

    def find(self, name_or_topic: str) -> tuple[str, RepoSpec]:
        items = self.all()
        q = str(name_or_topic).strip().strip("/")
        for topic, spec in items:
            if spec.name == q:
                return topic, spec
        for topic, spec in items:
            if spec.name.lower() == q.lower():
                return topic, spec
        in_topic = [(t, s) for t, s in items if t == q]
        if len(in_topic) == 1:
            return in_topic[0]
        known = ", ".join(s.name for _, s in items) or "none"
        raise ValueError(f"unknown or ambiguous repo {name_or_topic!r}; known repos: {known}")

    def in_topic(self, topic: str) -> list[tuple[str, RepoSpec]]:
        q = topic.strip().strip("/")
        return [(t, s) for t, s in self.all() if t == q or t.startswith(q + "/")]


@dataclass
class RepoAccess:
    name: str
    topic: str
    spec: RepoSpec
    root: Path
    git: Git
    remote_cache: bool

    @property
    def where(self) -> str:
        return "remote (read-only cache)" if self.remote_cache else "local clone"


def _remote_cache_path(cfg, spec: RepoSpec) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", spec.name)[:40]
    h = hashlib.sha1((spec.remote or "").encode()).hexdigest()[:8]
    return cfg.helpers.repo_cache_dir / f"{slug}-{h}"  # type: ignore[operator]


def open_repo_spec(cfg, topic: str, spec: RepoSpec) -> RepoAccess:
    """Open a local clone or read-only shallow cache for a RepoSpec."""
    hs = cfg.helpers
    if spec.use_local:
        root = spec.local_path.expanduser()  # type: ignore[union-attr]
        if not (root / ".git").exists():
            raise ValueError(f"{root} is not a git repository")
        return RepoAccess(spec.name, topic, spec, root, Git(root, hs.git_timeout_s), False)
    if not spec.remote:
        raise ValueError(f"repo {spec.name}: local_path missing and no remote configured")
    token = get_secret(hs.github_token_env)
    env = auth_env(spec.remote, token)
    cache = _remote_cache_path(cfg, spec)
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not (cache / ".git").is_dir():
        Git(cache.parent, hs.git_timeout_s, env, (token,)).out(
            "clone", "--depth", "1", "--no-tags", "--", spec.remote, str(cache))
        (cache / ".git" / "brain_synced").touch()
    git = Git(cache, hs.git_timeout_s, env, (token,))
    marker = cache / ".git" / "brain_synced"
    if not marker.exists() or time.time() - marker.stat().st_mtime >= hs.repo_fetch_ttl_s:
        git.out("fetch", "--depth", "1", "--no-tags", "origin", "HEAD")
        git.out("reset", "--hard", "-q", "FETCH_HEAD")
        marker.touch()
    return RepoAccess(spec.name, topic, spec, cache, git, True)


def open_repo(ctx: HelperContext, name_or_topic: str) -> RepoAccess:
    topic, spec = ctx.repos.find(name_or_topic)
    return open_repo_spec(ctx.cfg, topic, spec)


def _resolve_ref(acc: RepoAccess, ref: str | None) -> str | None:
    if ref is None:
        return None
    if not SAFE_REF.match(ref):
        raise ValueError(f"invalid ref {ref!r}")
    rc, out, _ = acc.git.run("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    if rc == 0:
        return out.decode().strip()
    if acc.remote_cache:
        try:
            acc.git.out("fetch", "--depth", "1", "--no-tags", "origin", ref)
            return acc.git.out("rev-parse", "--verify", "FETCH_HEAD^{commit}").strip()
        except GitError:
            pass
    raise ValueError(f"unknown ref {ref!r} in repo {acc.name}")


def _check_repo_path(path: str) -> str:
    p = str(path).replace("\\", "/").strip().lstrip("/")
    parts = p.split("/")
    if not p or "\0" in p or ".." in parts or ".git" in parts:
        raise PermissionError(f"path not allowed: {path!r}")
    return p


def _list_files(acc: RepoAccess, sha: str | None) -> list[str]:
    if sha is None:  # worktree: tracked + untracked, never ignored files
        out = acc.git.out("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    else:
        out = acc.git.out("ls-tree", "-r", "-z", "--name-only", sha)
    return sorted({p for p in out.split("\0") if p})


def _info(ctx: HelperContext, acc: RepoAccess) -> dict:
    g = acc.git
    info: dict = {"name": acc.name, "topic": acc.topic, "where": acc.where, "remote": acc.spec.remote,
                  "read_only": acc.remote_cache}
    rc, out, _ = g.run("symbolic-ref", "--short", "-q", "HEAD")
    info["branch"] = out.decode().strip() if rc == 0 else "(detached)"
    rc, out, _ = g.run("log", "-1", "--format=%h%x1f%cI%x1f%s")
    if rc == 0 and out:
        sha, date, subject = out.decode().strip().split("\x1f", 2)
        info["head"] = {"sha": sha, "date": date, "subject": subject[:120]}
    if not acc.remote_cache:
        rc, out, _ = g.run("status", "--porcelain=v2", "--branch")
        ahead = behind = 0
        changed = 0
        for line in out.decode("utf-8", "replace").splitlines():
            if line.startswith("# branch.ab"):
                m = re.search(r"\+(\d+) -(\d+)", line)
                if m:
                    ahead, behind = int(m.group(1)), int(m.group(2))
            elif not line.startswith("#"):
                changed += 1
        info.update(dirty=changed > 0, uncommitted_files=changed, unpushed_commits=ahead, behind=behind)
        if not info["remote"]:
            rc, out, _ = g.run("remote", "get-url", "origin")
            info["remote"] = out.decode().strip() if rc == 0 else None
    row = ctx.conn.execute("SELECT summary FROM repos WHERE topic=? AND name=?", (acc.topic, acc.name)).fetchone()
    info["summary"] = row["summary"] if row else None
    return info


@helper()
def repo_info(ctx: HelperContext, topic_or_name: str):
    """Repo summary, branch, remote, last commit, dirty/unpushed status (list if a topic has several repos)."""
    try:
        _, spec = ctx.repos.find(topic_or_name)
        return _info(ctx, open_repo(ctx, spec.name))
    except ValueError:
        found = ctx.repos.in_topic(topic_or_name)
        if not found:
            raise
        return [_info(ctx, open_repo(ctx, s.name)) for _, s in found]


@helper()
def repo_tree(ctx: HelperContext, repo: str, ref: str | None = None, depth: int = 2) -> str:
    """File tree of a repo (ref=None: working tree), directories collapsed beyond depth (<=5)."""
    acc = open_repo(ctx, repo)
    depth = max(1, min(int(depth), 5))
    entries: dict[str, int | None] = {}
    for p in _list_files(acc, _resolve_ref(acc, ref)):
        parts = p.split("/")
        if len(parts) <= depth:
            entries[p] = None
        else:
            d = "/".join(parts[:depth]) + "/"
            entries[d] = (entries.get(d) or 0) + 1
    lines = [f"{k}  ({v} files)" if v else k for k, v in sorted(entries.items())]
    if len(lines) > MAX_TREE_LINES:
        lines = lines[:MAX_TREE_LINES] + [f"[... truncated {len(lines) - MAX_TREE_LINES} entries, lower depth or use repo_grep ]"]
    return "\n".join(lines) or "(empty repository)"


@helper()
def repo_read(ctx: HelperContext, repo: str, path: str, ref: str | None = None, max_chars: int = 8000,
              start: int = 0) -> str:
    """Read a repo file (ref=None: working tree), bounded; ignored files are not readable."""
    acc = open_repo(ctx, repo)
    p = _check_repo_path(path)
    sha = _resolve_ref(acc, ref)
    if sha is None:
        if p not in _list_files(acc, None):
            raise FileNotFoundError(f"{p} not found (or ignored) in {acc.name}")
        real = Path(os.path.realpath(acc.root / p))
        if Path(os.path.realpath(acc.root)) not in real.parents:
            raise PermissionError(f"path escapes the repository: {path!r}")
        data = real.read_bytes()[:2_000_000]
    else:
        rc, data, err = acc.git.run("show", f"{sha}:{p}", max_bytes=2_000_000)
        if rc != 0:
            raise FileNotFoundError(f"{p} not found at {ref} in {acc.name}")
    if b"\x00" in data[:4096]:
        raise ValueError("binary file")
    return window(data.decode("utf-8", "replace"), start, ctx.cap(max_chars))


@helper()
def repo_grep(ctx: HelperContext, repo: str, pattern: str, ref: str | None = None, max_results: int = 30) -> list:
    """Regex (extended, case-insensitive) search in a repo. Returns ["path:line: text"]."""
    acc = open_repo(ctx, repo)
    sha = _resolve_ref(acc, ref)
    max_results = max(1, min(int(max_results), 100))
    args = ["grep", "-n", "-I", "-i", "-E", "-e", pattern]
    args += ["--untracked", "--"] if sha is None else [sha, "--"]
    rc, out, err = acc.git.run(*args, max_bytes=500_000)
    if rc == 1:
        return []
    if rc != 0:
        raise ValueError(f"invalid pattern or grep error: {err.strip()[:200]}")
    res = []
    for line in out.decode("utf-8", "replace").splitlines():
        if sha and line.startswith(sha + ":"):
            line = line[len(sha) + 1:]
        path, _, rest = line.partition(":")
        num, _, text = rest.partition(":")
        res.append(f"{path}:{num}: {text.strip()[:200]}")
        if len(res) >= max_results:
            res.append("[... more matches, narrow the pattern ]")
            break
    return res
