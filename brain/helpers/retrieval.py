"""Read-only retrieval helpers over the Drive mirror and the SQLite index."""
from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from brain.index.classify import classify
from brain.index.extract import inspect_pdf
from brain.index.hashing import sha256_file
from brain.index.scanner import is_ignored
from brain.index.search import search as fts_search
from brain.config.schema import DEFAULT_IGNORE

from .context import HelperContext, PathNotAllowed, read_window, window
from .registry import helper

MAX_LIST = 200
SNIPPET_CHARS = 240


def _clamp(v, lo: int, hi: int) -> int:
    try:
        v = int(v)
    except (TypeError, ValueError):
        v = lo
    return max(lo, min(v, hi))


def _topic_like(topic: str) -> tuple[str, str]:
    t = topic.strip().strip("/")
    like = t.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "/%"
    return t, like


def _effective_topic(ctx: HelperContext, topic: str | None) -> str | None:
    """Apply session default_topic when topic is None; allow 'all'/'*'/'""' to widen scope."""
    if topic is None:
        return ctx.default_topic
    cleaned = str(topic).strip().strip("/")
    if cleaned.lower() in ("", "*", "all"):
        return None
    return cleaned


@helper()
def search(ctx: HelperContext, query: str, topic: str | None = None, source: str | None = None,
           kind: str | None = None, k: int = 10) -> list:
    """Full-text search (accent-insensitive, prefix words). Defaults to session topic if scoped; pass topic="all" to widen. Returns [{path,source,topic,kind,snippet,score}]."""
    eff_topic = _effective_topic(ctx, topic)
    hits = fts_search(ctx.conn, query, topic=eff_topic, source=source, kind=kind, limit=_clamp(k, 1, 50))
    return [
        {"path": f"{h.source}/{h.rel_path}", "source": h.source, "topic": h.topic, "kind": h.kind,
         "snippet": h.snippet[:SNIPPET_CHARS], "score": round(h.score, 2)}
        for h in hits
    ]


def _describe(ctx: HelperContext, source: str | None, rel: str, is_dir: bool) -> dict:
    if source is None:
        return {}
    if is_dir:
        r = ctx.conn.execute("SELECT summary FROM folders WHERE source=? AND rel_path=?", (source, rel)).fetchone()
        return {"description": r["summary"]} if r and r["summary"] else {}
    r = ctx.conn.execute(
        "SELECT kind, short_description FROM files WHERE source=? AND rel_path=? AND status!='deleted'",
        (source, rel)).fetchone()
    if not r:
        return {}
    out = {"kind": r["kind"]}
    if r["short_description"]:
        out["description"] = r["short_description"]
    return out


@helper()
def list_dir(ctx: HelperContext, topic_or_path: str, depth: int = 1) -> list:
    """List a topic (merged across sources) or a path; entries have type, size and short description when known. depth<=3."""
    depth = _clamp(depth, 1, 3)
    raw = str(topic_or_path).strip()
    t = raw if raw.startswith("/") else raw.strip("/")
    if t in ("", "."):
        return [
            {"path": c, "type": "topic",
             "sources": [s for s in ctx.cfg.sources if (ctx.root / s / c).is_dir()]}
            for c in ctx.cfg.categories
        ]
    bases: list[Path]
    if t.split("/")[0] in ctx.cfg.categories:
        res = ctx.resolver.resolve_topic(t)
        if not res.sources:
            raise FileNotFoundError(f"topic not found in any source: {t}")
        bases = [Path(os.path.realpath(p)) for p in res.sources.values()]
    else:
        real = ctx.resolve_path(t)
        if not real.is_dir():
            raise NotADirectoryError(f"not a directory: {t}")
        bases = [real]

    out: list = []
    truncated = 0

    def walk(d: Path, level: int) -> None:
        nonlocal truncated
        source, rel = ctx.locate(d)
        ignore = ctx.cfg.rule_for(rel, source).ignore if source and rel else list(DEFAULT_IGNORE)
        try:
            entries = ctx.storage.iter_dir(d)
        except OSError:
            return
        for e in entries:
            erel = f"{rel}/{e.name}" if rel else e.name
            if e.name == ".git" or is_ignored(ignore, e.name, erel, e.is_dir):
                continue
            if not (e.is_dir or e.is_file):
                continue
            if len(out) >= MAX_LIST:
                truncated += 1
                continue
            item = {"path": ctx.display(e.path), "type": "dir" if e.is_dir else classify(e.name)[0]}
            if e.is_file:
                item["size"] = ctx.storage.stat(e.path).size
            desc = _describe(ctx, source, erel, e.is_dir)
            if e.is_file:
                item["type"] = desc.pop("kind", item["type"])
            item.update(desc)
            out.append(item)
            if e.is_dir and level < depth:
                walk(e.path, level + 1)

    for b in bases:
        walk(b, 1)
    if truncated:
        out.append(f"[... truncated {truncated} entries, list a narrower path ]")
    return out


@helper()
def read_index(ctx: HelperContext, topic: str, max_chars: int = 6000, start: int = 0) -> str:
    """INDEX.md of a topic folder (one section per source that has one)."""
    t = ctx.resolver.validate(topic)
    parts = []
    for s in ctx.cfg.sources:
        p = ctx.cfg.service_dir / "index" / s / t / "INDEX.md"  # type: ignore[operator]
        if p.is_file():
            parts.append(f"## [{s}] {t}\n{p.read_text(encoding='utf-8', errors='replace')}")
    if not parts:
        return f"No INDEX.md for topic {t} yet. Use list_dir('{t}') or search()."
    return window("\n\n".join(parts), start, ctx.cap(max_chars, 6000))


@helper()
def read_file(ctx: HelperContext, path: str, start: int = 0, max_chars: int = 8000) -> str:
    """Text/markdown/code file, bounded: chars [start, start+max_chars). For PDFs use read_pdf."""
    real = ctx.resolve_path(path)
    if not real.is_file():
        raise FileNotFoundError(f"not a file: {path}")
    if real.suffix.lower() == ".pdf":
        raise ValueError("PDF file: use read_pdf(path)")
    with ctx.storage.open_binary(real) as f:
        if b"\x00" in f.read(4096):
            raise ValueError("binary file: use file_info(path)")
    return read_window(real, start, ctx.cap(max_chars))


def parse_pages(pages, n_pages: int) -> list[int]:
    """None=all, int, '1-3,5' or list; 1-based in, 0-based out."""
    if pages is None:
        return list(range(n_pages))
    if isinstance(pages, int):
        items = [pages]
    elif isinstance(pages, str):
        items = []
        for part in pages.split(","):
            part = part.strip()
            if not part:
                continue
            a, _, b = part.partition("-")
            try:
                lo, hi = int(a), int(b or a)
            except ValueError:
                raise ValueError(f"bad pages spec: {pages!r}") from None
            items.extend(range(lo, hi + 1))
    else:
        items = [int(x) for x in pages]
    out = []
    for p in items:
        if not 1 <= p <= n_pages:
            raise ValueError(f"page {p} out of range (document has {n_pages} pages)")
        out.append(p - 1)
    return out[:500]


def _transcript(ctx: HelperContext, real: Path, start: int, max_chars: int) -> str:
    source, rel = ctx.locate(real)
    if source is None:
        return "No transcript available for files outside the sources."
    tp = ctx.transcript_path(source, rel)
    if not tp.is_file():
        return f"No transcript stored yet for {ctx.display(real)} (handwritten PDF, not transcribed)."
    return window(tp.read_text(encoding="utf-8", errors="replace"), start, max_chars)


@helper()
def read_pdf(ctx: HelperContext, path: str, pages=None, max_chars: int = 8000, start: int = 0) -> str:
    """PDF text layer (pages: None, 3, '1-3,5'; 1-based) or the stored transcript if handwritten."""
    import pymupdf

    real = ctx.resolve_path(path)
    if not real.is_file() or real.suffix.lower() != ".pdf":
        raise FileNotFoundError(f"not a PDF file: {path}")
    max_chars = ctx.cap(max_chars)
    row = ctx.file_row(real)
    kind = row["kind"] if row else inspect_pdf(real, ctx.cfg.scan)[0]
    if kind == "pdf_handwritten":
        return _transcript(ctx, real, start, max_chars)
    with pymupdf.open(real) as doc:
        idx = parse_pages(pages, doc.page_count)
        chunks, total = [], 0
        for i in idx:
            text = doc[i].get_text("text").strip()
            chunks.append(f"--- page {i + 1} ---\n{text}")
            total += len(text)
            if total > start + max_chars + 50_000:  # enough to know it is truncated
                break
    return window("\n".join(chunks), start, max_chars)


@helper()
def read_transcript(ctx: HelperContext, path: str, start: int = 0, max_chars: int = 8000) -> str:
    """Stored transcript of a handwritten PDF (path of the PDF)."""
    real = ctx.resolve_path(path)
    return _transcript(ctx, real, start, ctx.cap(max_chars))


@helper()
def grep(ctx: HelperContext, pattern: str, topic: str | None = None, max_results: int = 30,
         ignore_case: bool = True) -> list:
    """Regex search in notes, code and transcripts (live file content). Defaults to session topic; pass topic="all" to widen. Returns ["path:line: text"]."""
    try:
        rx = re.compile(pattern, re.I if ignore_case else 0)
    except re.error as e:
        raise ValueError(f"invalid regex: {e}") from None
    max_results = _clamp(max_results, 1, 100)
    eff_topic = _effective_topic(ctx, topic)
    sql = "SELECT source, rel_path FROM files WHERE kind IN ('note','code') AND status!='deleted'"
    args: list = []
    if eff_topic:
        t, like = _topic_like(eff_topic)
        sql += " AND (topic = ? OR topic LIKE ? ESCAPE '\\')"
        args += [t, like]
    sql += " ORDER BY source, rel_path"
    paths = [ctx.root / r["source"] / r["rel_path"] for r in ctx.conn.execute(sql, args)]
    tbase = ctx.cfg.service_dir / "transcripts"  # type: ignore[operator]
    for s in ctx.cfg.sources:
        base = tbase / s / (eff_topic.strip("/") if eff_topic else "")
        if base.is_dir():
            paths += sorted(base.rglob("*.md"))

    results: list = []
    deadline = time.monotonic() + ctx.cfg.helpers.grep_timeout_s
    limit_bytes = ctx.cfg.helpers.grep_max_file_bytes
    for p in paths:
        try:
            if p.stat().st_size > limit_bytes:
                continue
            real = ctx.resolve_path(str(p))
            with open(real, "r", encoding="utf-8", errors="replace") as f:
                for n, line in enumerate(f, 1):
                    if rx.search(line[:2000]):
                        results.append(f"{ctx.display(real)}:{n}: {line.strip()[:200]}")
                        if len(results) >= max_results:
                            results.append("[... more matches, narrow topic or pattern ]")
                            return results
        except (OSError, PathNotAllowed):
            continue
        if time.monotonic() > deadline:
            results.append("[... grep time limit reached, narrow topic or pattern ]")
            break
    return results


@helper()
def file_info(ctx: HelperContext, path: str) -> dict:
    """Metadata of a file or folder: kind, size, mtime, sha256, status, description, transcript."""
    real = ctx.resolve_path(path)
    if not real.exists():
        raise FileNotFoundError(f"no such path: {path}")
    source, rel = ctx.locate(real)
    info: dict = {"path": ctx.display(real)}
    if real.is_dir():
        info["type"] = "dir"
        if source:
            r = ctx.conn.execute("SELECT * FROM folders WHERE source=? AND rel_path=?", (source, rel)).fetchone()
            if r:
                info.update(topic=r["topic"], content_hash=r["content_hash"], detail_level=r["detail_level"],
                            summary=r["summary"], index_md=r["index_md_path"])
        return info
    st = real.stat()
    kind, ext = classify(real.name)
    info.update(type="file", kind=kind, ext=ext, size=st.st_size,
                mtime=datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(timespec="seconds"))
    row = ctx.file_row(real)
    if row:
        info.update(source=row["source"], topic=row["topic"], kind=row["kind"], status=row["status"],
                    short_description=row["short_description"], indexed_at=row["indexed_at"], indexed=True)
        info["sha256"] = row["sha256"] if row["size"] == st.st_size and row["mtime"] == st.st_mtime_ns \
            else sha256_file(real, ctx.storage)
        if row["kind"] == "pdf_handwritten":
            info["transcript"] = ctx.transcript_path(row["source"], row["rel_path"]).is_file()
    else:
        info["indexed"] = False
        info["sha256"] = sha256_file(real, ctx.storage) if st.st_size <= 100_000_000 else None
    return info


@helper()
def read_summaries(ctx: HelperContext, topic: str, limit: int = 5, max_chars: int = 6000) -> str:
    """Most recent past chat summaries for a topic (and its subtopics), newest first."""
    t = ctx.resolver.validate(topic)
    base = ctx.cfg.service_dir / "summaries" / t  # type: ignore[operator]
    files = sorted(base.rglob("*.md"), key=lambda p: p.name, reverse=True) if base.is_dir() else []
    files = files[: _clamp(limit, 1, 20)]
    if not files:
        return f"No summaries for topic {t}."
    budget = ctx.cap(max_chars, 6000)
    parts: list[str] = []
    for p in files:
        try:
            label = ctx.display(Path(os.path.realpath(p)))
        except ValueError:
            label = p.name
        parts.append(f"### {label}\n{p.read_text(encoding='utf-8', errors='replace').strip()}")
    return window("\n\n".join(parts), 0, budget)
