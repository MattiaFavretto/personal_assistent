"""Topic context block for prompts: multi-source content, INDEX.md, transcripts, and budgeted past summaries."""
from __future__ import annotations

import os
from pathlib import Path

from brain.fs.topics import TopicResolver
from brain.helpers import HelperContext, call
from brain.index.search import search as fts_search
from brain.indexing.frontmatter import parse_frontmatter
from brain.models.types import estimate_tokens


def _topic_like(topic: str) -> str:
    return topic.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "/%"


def _clip_chars(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    if limit <= 20:
        return text[:limit]
    return text[: limit - 15].rstrip() + "\n[... trimmed]"


def _pack_within_budget(items: list[tuple[str, str]], tok_budget: int, char_budget: int) -> str:
    """Pack (label, body) blocks newest/most-relevant-first without exceeding token or char budgets."""
    if not items or tok_budget <= 0 or char_budget <= 0:
        return ""
    blocks: list[str] = []
    used_chars = 0
    used_tokens = 0
    for label, body in items:
        block = f"### {label}\n{body.strip()}"
        btoks = estimate_tokens(block)
        bchars = len(block) + (2 if blocks else 0)
        if used_tokens + btoks > tok_budget or used_chars + bchars > char_budget:
            if not blocks:
                # Fit a trimmed slice of the highest-priority item rather than returning nothing
                max_slice = max(80, min(char_budget, tok_budget * 4) - len(label) - 10)
                trimmed = f"### {label}\n{_clip_chars(body, max_slice)}"
                if estimate_tokens(trimmed) <= tok_budget and len(trimmed) <= char_budget:
                    blocks.append(trimmed)
            break
        blocks.append(block)
        used_tokens += btoks
        used_chars += bchars
    return "\n\n".join(blocks)


def _resolve_summary_path(ctx: HelperContext, rel_or_abs: str) -> Path | None:
    p = Path(rel_or_abs)
    candidates = [p] if p.is_absolute() else [
        ctx.cfg.drive_root / p,
        ctx.cfg.service_dir / p,  # type: ignore[operator]
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _display_label(ctx: HelperContext, path: Path) -> str:
    try:
        return ctx.display(Path(os.path.realpath(path)))
    except ValueError:
        return path.name


def _load_topic_summaries(ctx: HelperContext, topic: str, tok_budget: int, char_budget: int) -> str:
    """Retrieve topic/subtopic summaries from SQLite index (plus disk fallback), newest first."""
    t = topic.strip("/")
    like = _topic_like(t)
    rows = ctx.conn.execute(
        "SELECT path, created_at FROM summaries WHERE topic = ? OR topic LIKE ? ESCAPE '\\' "
        "ORDER BY created_at DESC, id DESC",
        (t, like),
    ).fetchall()

    seen_real: set[str] = set()
    items: list[tuple[str, str]] = []
    for r in rows:
        p = _resolve_summary_path(ctx, r["path"])
        if p is None:
            continue
        rp = os.path.realpath(p)
        if rp in seen_real:
            continue
        seen_real.add(rp)
        items.append((_display_label(ctx, p), p.read_text(encoding="utf-8", errors="replace")))

    # Fallback for any .md summary files placed directly under _brain/summaries/<topic> without DB row
    base = ctx.cfg.service_dir / "summaries" / t  # type: ignore[operator]
    if base.is_dir():
        disk_files = sorted(base.rglob("*.md"), key=lambda p: p.name, reverse=True)
        for p in disk_files:
            rp = os.path.realpath(p)
            if rp in seen_real:
                continue
            seen_real.add(rp)
            items.append((_display_label(ctx, p), p.read_text(encoding="utf-8", errors="replace")))

    return _pack_within_budget(items, tok_budget, char_budget)


def _load_global_summaries(ctx: HelperContext, first_user_message: str | None,
                           tok_budget: int, char_budget: int) -> str:
    """For global chats, retrieve past summaries by FTS relevance to the first user message."""
    if not first_user_message or not first_user_message.strip():
        return ""
    hits = fts_search(ctx.conn, first_user_message, kind="summary", limit=10, mode="any")
    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    for h in hits:
        p = _resolve_summary_path(ctx, f"{h.source}/{h.rel_path}")
        if p is None:
            p = _resolve_summary_path(ctx, h.rel_path)
        if p is None:
            continue
        rp = os.path.realpath(p)
        if rp in seen:
            continue
        seen.add(rp)
        items.append((_display_label(ctx, p), p.read_text(encoding="utf-8", errors="replace")))
    return _pack_within_budget(items, tok_budget, char_budget)


def _read_topic_file_snippet(ctx: HelperContext, row, per_file_cap: int) -> str:
    src = row["source"]
    rel = row["rel_path"]
    kind = row["kind"]
    if kind == "pdf_handwritten":
        tp = ctx.transcript_path(src, rel)
        if tp.is_file():
            raw = tp.read_text(encoding="utf-8", errors="replace")
            _, body = parse_frontmatter(raw)
            return _clip_chars(body or raw, per_file_cap)
        return ""
    fts_text = (row["fts_text"] or "").strip()
    if fts_text:
        return _clip_chars(fts_text, per_file_cap)
    if kind in ("note", "code", "transcript"):
        fp = ctx.cfg.drive_root / src / rel
        if fp.is_file():
            try:
                return _clip_chars(fp.read_text(encoding="utf-8", errors="replace"), per_file_cap)
            except OSError:
                return ""
    return ""


def _load_topic_sources_content(ctx: HelperContext, topic: str, char_budget: int) -> str:
    """Load indexed entries, transcripts, and excerpts from drive, obsidian, and tablet at once."""
    if char_budget <= 0:
        return ""
    t = topic.strip("/")
    like = _topic_like(t)
    rows = ctx.conn.execute(
        "SELECT f.source, f.rel_path, f.topic, f.kind, f.short_description, fts.text AS fts_text "
        "FROM files f LEFT JOIN files_fts fts ON fts.rowid = f.id "
        "WHERE f.status != 'deleted' AND (f.topic = ? OR f.topic LIKE ? ESCAPE '\\') "
        "ORDER BY f.topic, f.source, f.rel_path",
        (t, like),
    ).fetchall()
    if not rows:
        return ""

    by_source: dict[str, list] = {}
    for r in rows:
        if r["source"] in ctx.cfg.sources:
            by_source.setdefault(r["source"], []).append(r)

    active = [s for s in ctx.cfg.sources if s in by_source]
    if not active:
        return ""

    per_source_cap = max(300, char_budget // len(active))
    per_file_cap = min(ctx.cfg.sessions.topic_per_file_chars, max(200, per_source_cap))
    sections: list[str] = []

    for src in active:
        s_lines = [f"### [{src}]"]
        s_used = len(s_lines[0])
        for r in by_source[src]:
            desc = f" — {r['short_description']}" if r["short_description"] else ""
            header = f"- `{r['source']}/{r['rel_path']}` ({r['kind']}, topic={r['topic']}){desc}"
            snippet = _read_topic_file_snippet(ctx, r, per_file_cap)
            entry = f"{header}\n  {snippet.replace(chr(10), chr(10) + '  ')}" if snippet else header
            if s_used + len(entry) + 1 > per_source_cap:
                if len(s_lines) == 1:
                    s_lines.append(_clip_chars(entry, per_source_cap - s_used - 2))
                else:
                    s_lines.append("  [... more items omitted for budget]")
                break
            s_lines.append(entry)
            s_used += len(entry) + 1
        sections.append("\n".join(s_lines))

    return _clip_chars("\n\n".join(sections), char_budget)


def _load_subtopic_indexes(ctx: HelperContext, subtopics: list[str], char_budget: int) -> str:
    if not subtopics or char_budget <= 0:
        return ""
    blocks: list[str] = []
    used = 0
    for st in subtopics[:15]:
        for src in ctx.cfg.sources:
            p = ctx.cfg.service_dir / "index" / src / st / "INDEX.md"  # type: ignore[operator]
            if not p.is_file():
                continue
            txt = p.read_text(encoding="utf-8", errors="replace").strip()
            blk = f"### [{src}] {st}\n{_clip_chars(txt, 600)}"
            if used + len(blk) > char_budget:
                return "\n\n".join(blocks)
            blocks.append(blk)
            used += len(blk) + 2
    return "\n\n".join(blocks)


def build_topic_context(
    ctx: HelperContext,
    topic: str | None,
    index_chars: int = 4000,
    summaries_chars: int = 3000,
    *,
    first_user_message: str | None = None,
    summary_budget_tokens: int | None = None,
) -> str:
    cfg = ctx.cfg
    tok_budget = summary_budget_tokens if summary_budget_tokens is not None else cfg.sessions.summary_budget_tokens

    if not topic:
        lines = [
            "Scope: all topics. Categories: " + ", ".join(cfg.categories)
            + ". Sources: " + ", ".join(cfg.sources) + "."
        ]
        summ = _load_global_summaries(ctx, first_user_message, tok_budget, summaries_chars)
        if summ:
            lines.append("Relevant past chat summaries:\n" + summ)
        return "\n".join(lines)

    res = TopicResolver(cfg, ctx.storage).resolve_topic(topic)
    subs = ctx.resolver.list_subtopics(res.topic)
    lines = [
        f"Topic: {res.topic}",
        "Sources that have this topic: " + (", ".join(res.sources) or "none (topic folder not found)"),
        f"Default search scope: {res.topic!r} (pass topic='all' in search()/grep() to widen beyond this topic).",
    ]
    if subs:
        lines.append("Subtopics: " + ", ".join(s.rsplit("/", 1)[-1] for s in subs[:30]))

    idx = call(ctx, "read_index", [res.topic], {"max_chars": index_chars})
    lines.append("INDEX.md:\n" + idx)
    if subs and len(idx) < index_chars:
        sub_idx = _load_subtopic_indexes(ctx, subs, index_chars - len(idx))
        if sub_idx:
            lines.append("Subtopic INDEX.md summaries:\n" + sub_idx)

    content = _load_topic_sources_content(ctx, res.topic, cfg.sessions.topic_content_chars)
    if content:
        lines.append("Loaded topic content (drive, obsidian, tablet):\n" + content)

    summ = _load_topic_summaries(ctx, res.topic, tok_budget, summaries_chars)
    if summ:
        lines.append("Past chat summaries on this topic (newest first):\n" + summ)
    return "\n".join(lines)
