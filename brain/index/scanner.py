"""Incremental filesystem scanner. Pure filesystem + SQLite, no model calls."""
from __future__ import annotations

import fnmatch
import json
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from brain.config.schema import BrainConfig
from brain.fs.storage import LocalStorage, Storage
from brain.fs.topics import TopicResolver

from .classify import classify
from .extract import extract
from .hashing import folder_hash, sha256_file


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_ignored(patterns: list[str], name: str, rel: str, is_dir: bool) -> bool:
    """Glob match. Trailing '/' = directories only. Patterns containing '/' are
    matched against the source-relative path, others against the bare name."""
    for p in patterns:
        if p.endswith("/") and not is_dir:
            continue
        g = p.rstrip("/")
        if fnmatch.fnmatch(rel if "/" in g else name, g):
            return True
    return False


@dataclass
class Change:
    change: str  # new | changed | deleted
    source: str
    rel_path: str


@dataclass
class ScanReport:
    changes: list[Change] = field(default_factory=list)
    unchanged: int = 0
    folders_changed: list[tuple[str, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    duration_s: float = 0.0

    def count(self, kind: str) -> int:
        return sum(1 for c in self.changes if c.change == kind)

    @property
    def new(self) -> int: return self.count("new")
    @property
    def changed(self) -> int: return self.count("changed")
    @property
    def deleted(self) -> int: return self.count("deleted")
    @property
    def total_changes(self) -> int: return len(self.changes)

    def stats(self) -> dict:
        return {"new": self.new, "changed": self.changed, "deleted": self.deleted,
                "unchanged": self.unchanged, "folders_changed": len(self.folders_changed),
                "errors": len(self.errors), "duration_s": round(self.duration_s, 3)}


class Scanner:
    def __init__(self, cfg: BrainConfig, conn: sqlite3.Connection, storage: Storage | None = None):
        self.cfg, self.conn = cfg, conn
        self.st = storage or LocalStorage()
        self.resolver = TopicResolver(cfg, self.st)

    # ------------------------------------------------------------------ API
    def scan(self, topic: str | None = None) -> ScanReport:
        """Scan all sources (or only ``topic``'s subtree). Idempotent."""
        t0 = time.monotonic()
        started = _now()
        prefix = self.resolver.validate(topic) if topic else None
        report = ScanReport()
        try:
            for source in self.cfg.sources:
                self._scan_source(source, prefix, report)
            report.duration_s = time.monotonic() - t0
            self.conn.execute(
                "INSERT INTO runs(kind, started_at, finished_at, stats_json) VALUES (?,?,?,?)",
                ("scan", started, _now(), json.dumps({**report.stats(), "topic": prefix})),
            )
            self.conn.commit()
        except BaseException:
            self.conn.rollback()
            raise
        return report

    # ------------------------------------------------------------- internals
    def _walk(self, source: str, abs_dir: Path, rel: str,
              dirs: list[str], files: list[tuple[str, Path]], report: ScanReport) -> None:
        rule = self.cfg.rule_for(rel, source)
        if not rule.index_enabled:
            return
        try:
            entries = self.st.iter_dir(abs_dir)
        except OSError as e:
            report.errors.append(f"{source}:{rel}: {e}")
            return
        dirs.append(rel)
        for e in entries:
            child = f"{rel}/{e.name}"
            if e.is_dir:
                if not is_ignored(rule.ignore, e.name, child, True):
                    self._walk(source, e.path, child, dirs, files, report)
            elif e.is_file and not is_ignored(rule.ignore, e.name, child, False):
                files.append((child, e.path))

    def _scan_source(self, source: str, prefix: str | None, report: ScanReport) -> None:
        root = self.cfg.drive_root / source
        starts = [prefix] if prefix else list(self.cfg.categories)
        dirs: list[str] = []
        files: list[tuple[str, Path]] = []
        for start in starts:
            d = root / start
            if self.st.is_dir(d):
                self._walk(source, d, start, dirs, files, report)

        def in_scope(rel: str) -> bool:
            return prefix is None or rel == prefix or rel.startswith(prefix + "/")

        existing = {
            r["rel_path"]: r
            for r in self.conn.execute("SELECT * FROM files WHERE source=?", (source,))
        }
        seen: set[str] = set()
        for rel, abs_path in files:
            if self._process_file(source, rel, abs_path, existing.get(rel), report):
                seen.add(rel)

        for rel, row in existing.items():
            if row["status"] != "deleted" and in_scope(rel) and rel not in seen:
                self.conn.execute("UPDATE files SET status='deleted', indexed_at=NULL WHERE id=?", (row["id"],))
                self.conn.execute("DELETE FROM files_fts WHERE rowid=?", (row["id"],))
                report.changes.append(Change("deleted", source, rel))

        self._update_folders(source, set(dirs), in_scope, report)

    def _process_file(self, source: str, rel: str, abs_path: Path, row: sqlite3.Row | None,
                      report: ScanReport) -> bool:
        """Returns False if the file vanished/unreadable (treated as not seen)."""
        try:
            fst = self.st.stat(abs_path)
            alive = row is not None and row["status"] != "deleted"
            if alive and row["size"] == fst.size and row["mtime"] == fst.mtime_ns:
                report.unchanged += 1
                return True
            sha = sha256_file(abs_path, self.st)
            if alive and row["sha256"] == sha:  # touched, content identical
                self.conn.execute("UPDATE files SET size=?, mtime=? WHERE id=?",
                                  (fst.size, fst.mtime_ns, row["id"]))
                report.unchanged += 1
                return True
            kind, ext = classify(abs_path.name)
            kind, text, note = extract(abs_path, kind, ext, self.st, self.cfg.scan)
        except OSError as e:
            report.errors.append(f"{source}:{rel}: {e}")
            return False
        if note:
            report.errors.append(f"{source}:{rel}: {note}")
        topic = rel.rpartition("/")[0]
        status = "skipped" if kind == "other" else ("changed" if alive else "new")
        desc = row["short_description"] if row is not None else None
        if row is None:
            cur = self.conn.execute(
                "INSERT INTO files(source, rel_path, topic, kind, ext, size, mtime, sha256, status)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (source, rel, topic, kind, ext, fst.size, fst.mtime_ns, sha, status))
            fid = cur.lastrowid
        else:
            fid = row["id"]
            self.conn.execute(
                "UPDATE files SET topic=?, kind=?, ext=?, size=?, mtime=?, sha256=?, status=?,"
                " indexed_at=NULL WHERE id=?",
                (topic, kind, ext, fst.size, fst.mtime_ns, sha, status, fid))
        self.conn.execute("DELETE FROM files_fts WHERE rowid=?", (fid,))
        self.conn.execute(
            "INSERT INTO files_fts(rowid, path, short_description, text) VALUES (?,?,?,?)",
            (fid, f"{source}/{rel}", desc or "", text))
        report.changes.append(Change("changed" if alive else "new", source, rel))
        return True

    def _update_folders(self, source: str, seen_dirs: set[str], in_scope, report: ScanReport) -> None:
        old = {r["rel_path"]: r for r in self.conn.execute("SELECT * FROM folders WHERE source=?", (source,))}
        for rel in [r for r in old if in_scope(r) and r not in seen_dirs]:
            self.conn.execute("DELETE FROM folders WHERE id=?", (old.pop(rel)["id"],))
        all_dirs = set(old) | seen_dirs  # ancestors outside scope already in DB

        files_by_dir: dict[str, list[tuple[str, str]]] = {}
        for r in self.conn.execute(
                "SELECT rel_path, topic, sha256 FROM files WHERE source=? AND status!='deleted'", (source,)):
            files_by_dir.setdefault(r["topic"], []).append((r["rel_path"].rpartition("/")[2], r["sha256"]))
        children: dict[str, list[str]] = {}
        for d in all_dirs:
            children.setdefault(d.rpartition("/")[0], []).append(d)

        hashes: dict[str, str] = {}
        for d in sorted(all_dirs, key=lambda x: x.count("/"), reverse=True):  # deepest first
            subs = [(c.rpartition("/")[2], hashes[c]) for c in children.get(d, [])]
            hashes[d] = folder_hash(files_by_dir.get(d, []), subs)

        for d in sorted(all_dirs):
            detail = self.cfg.rule_for(d, source).index_detail
            row = old.get(d)
            if row is None:
                self.conn.execute(
                    "INSERT INTO folders(source, rel_path, topic, content_hash, detail_level, updated_at)"
                    " VALUES (?,?,?,?,?,?)", (source, d, d, hashes[d], detail, _now()))
                report.folders_changed.append((source, d))
            elif row["content_hash"] != hashes[d]:
                self.conn.execute(
                    "UPDATE folders SET content_hash=?, detail_level=?, updated_at=? WHERE id=?",
                    (hashes[d], detail, _now(), row["id"]))
                report.folders_changed.append((source, d))
            elif row["detail_level"] != detail:
                self.conn.execute("UPDATE folders SET detail_level=? WHERE id=?", (detail, row["id"]))
