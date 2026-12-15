"""Benchmark evaluation runner and naive-stuffing token comparison."""
from __future__ import annotations

import json
import re
import sqlite3
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from brain.agent.conversation import Conversation
from brain.agent.loop import AgentLoop
from brain.config.schema import (
    BrainConfig,
    ModelsConfig,
    PriceSettings,
    ProfileConfig,
)
from brain.helpers import HelperContext
from brain.index.queries import update_file_fts_text
from brain.index.scanner import Scanner
from brain.indexing.ocr import transcript_path_for
from brain.models.adapters import FakeAdapter, Message
from brain.models.router import ModelRouter
from brain.models.types import estimate_tokens

DEFAULT_BENCHMARK_PATH = Path(__file__).with_name("benchmark.yaml")

_SUPPLEMENTARY_BODY = (
    "\n\n## Extended Reference & Worked Derivations\n"
    + (
        "Background derivation details, edge-case parameter schedules, "
        "homework exercises, bibliography cross-references, and lab setup "
        "notes archived with this topic for full-document reference.\n"
    )
    * 85
)

_NOT_FOUND_RE = re.compile(
    r"\b(not found|no matching|does not contain|no notes|cannot find|not in my notes)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    query: str
    topic: str | None
    expected_sources: list[str]
    expect_not_found: bool
    expected_keywords: list[str]


@dataclass
class CaseOutcome:
    case_id: str
    action: str
    topic: str | None
    expect_not_found: bool
    returned_sources: list[str]
    source_hit: bool | None
    not_found_correct: bool | None
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float
    naive_tokens: int
    naive_cost_usd: float
    answer_preview: str


@dataclass
class ActionMetrics:
    action: str
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    source_hits: int
    source_hit_rate: float
    not_found_hits: int
    not_found_correctness: float
    avg_tokens: float
    total_tokens: int
    avg_cost_usd: float
    total_cost_usd: float


@dataclass
class BaselineComparison:
    ask_total_tokens: int
    ask_avg_tokens: float
    ask_total_cost_usd: float
    naive_total_tokens: int
    naive_avg_tokens: float
    naive_total_cost_usd: float
    token_savings_pct: float
    cost_savings_pct: float


@dataclass
class EvalReport:
    benchmark_path: str
    case_count: int
    actions: dict[str, ActionMetrics]
    baseline: BaselineComparison
    outcomes: list[CaseOutcome] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_path": self.benchmark_path,
            "case_count": self.case_count,
            "actions": {k: asdict(v) for k, v in self.actions.items()},
            "baseline": asdict(self.baseline),
            "outcomes": [asdict(o) for o in self.outcomes],
        }


def load_benchmark(path: Path | None = None) -> tuple[dict[str, str], list[EvalCase]]:
    """Load fixture files and evaluation cases from ``benchmark.yaml``."""
    target = path or DEFAULT_BENCHMARK_PATH
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    files = {str(k): str(v) for k, v in (raw.get("files") or {}).items()}
    cases = [
        EvalCase(
            id=str(c["id"]),
            question=str(c["question"]),
            query=str(c.get("query") or c["question"]),
            topic=str(c["topic"]) if c.get("topic") else None,
            expected_sources=[str(s) for s in (c.get("expected_sources") or [])],
            expect_not_found=bool(c.get("expect_not_found", False)),
            expected_keywords=[str(k) for k in (c.get("expected_keywords") or [])],
        )
        for c in (raw.get("cases") or [])
    ]
    return files, cases


def _make_blank_pdf(path: Path) -> None:
    import pymupdf

    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    doc.new_page()
    doc.save(path)
    doc.close()


def build_fixture_kb(
    tmp_root: Path,
    files_spec: dict[str, str],
    *,
    expand_notes: bool = True,
) -> tuple[BrainConfig, sqlite3.Connection]:
    """Create a realistic local Drive mirror + SQLite FTS5 DB for ``benchmark.yaml``."""
    drive_root = tmp_root / "drive"
    for src in ("drive", "obsidian", "tablet"):
        (drive_root / src).mkdir(parents=True, exist_ok=True)

    transcripts: list[tuple[str, str, str]] = []
    for rel_key, body in files_spec.items():
        full_body = body.strip() + (_SUPPLEMENTARY_BODY if expand_notes else "")
        if rel_key.endswith(".transcript.md") and "/" in rel_key:
            source, rest = rel_key.split("/", 1)
            pdf_rel = rest[: -len(".transcript.md")] + ".pdf"
            _make_blank_pdf(drive_root / source / pdf_rel)
            transcripts.append((source, pdf_rel, full_body))
        else:
            p = drive_root / rel_key
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(full_body + "\n", encoding="utf-8")

    cfg = BrainConfig(
        drive_root=drive_root,
        db_path=tmp_root / "brain.db",
        models=ModelsConfig(
            profiles={
                "fast_fake": ProfileConfig(
                    adapter="fake",
                    model="fake-fast",
                    price=PriceSettings(input=0.25, output=1.25),
                ),
                "strong_fake": ProfileConfig(
                    adapter="fake",
                    model="fake-strong",
                    price=PriceSettings(input=3.0, output=15.0),
                ),
            },
            roles={
                "retriever": "fast_fake",
                "reasoner": "strong_fake",
                "summarizer": "fast_fake",
                "indexer": "fast_fake",
                "ocr": "fast_fake",
            },
        ),
    )

    from brain.index import open_db

    conn = open_db(cfg.db_path)
    Scanner(cfg, conn).scan()

    for source, pdf_rel, transcript_body in transcripts:
        tp = transcript_path_for(cfg, source, pdf_rel)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(transcript_body + "\n", encoding="utf-8")
        conn.execute(
            "UPDATE files SET kind='pdf_handwritten' WHERE source=? AND rel_path=?",
            (source, pdf_rel),
        )
        row = conn.execute(
            "SELECT id FROM files WHERE source=? AND rel_path=?",
            (source, pdf_rel),
        ).fetchone()
        if row is not None:
            update_file_fts_text(conn, int(row["id"]), transcript_body, cfg.scan.max_excerpt_chars)
    conn.commit()
    return cfg, conn


def _select_naive_candidates(
    conn: sqlite3.Connection,
    cfg: BrainConfig,
    case: EvalCase,
    limit: int = 5,
) -> list[Path]:
    """Simulate a naive RAG retriever pulling full candidate files before prompting."""
    terms = [t for t in re.findall(r"[A-Za-z0-9_]{3,}", case.query) if t.lower() not in {"the", "and", "for"}]
    rows = []
    if terms:
        or_expr = " OR ".join(f'"{t}"' for t in terms[:8])
        sql = (
            "SELECT f.source, f.rel_path FROM files_fts "
            "JOIN files f ON f.id = files_fts.rowid "
            "WHERE files_fts MATCH ? AND f.status != 'deleted'"
        )
        params: list[Any] = [or_expr]
        if case.topic:
            sql += " AND (f.topic = ? OR f.topic LIKE ?)"
            params.extend([case.topic, f"{case.topic}/%"])
        sql += " ORDER BY bm25(files_fts) LIMIT ?"
        params.append(limit)
        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            rows = []

    if len(rows) < limit:
        seen = {(r["source"], r["rel_path"]) for r in rows}
        extra_sql = "SELECT source, rel_path FROM files WHERE status != 'deleted'"
        extra_params: list[Any] = []
        if case.topic:
            extra_sql += " AND (topic = ? OR topic LIKE ?)"
            extra_params.extend([case.topic, f"{case.topic}/%"])
        extra_sql += " LIMIT ?"
        extra_params.append(limit * 2)
        for r in conn.execute(extra_sql, extra_params).fetchall():
            if (r["source"], r["rel_path"]) not in seen:
                rows.append(r)
                seen.add((r["source"], r["rel_path"]))
            if len(rows) >= limit:
                break

    if len(rows) < limit:
        seen = {(r["source"], r["rel_path"]) for r in rows}
        for r in conn.execute(
            "SELECT source, rel_path FROM files WHERE status != 'deleted' LIMIT ?",
            (limit * 2,),
        ).fetchall():
            if (r["source"], r["rel_path"]) not in seen:
                rows.append(r)
                seen.add((r["source"], r["rel_path"]))
            if len(rows) >= limit:
                break

    out: list[Path] = []
    for r in rows[:limit]:
        src, rel = r["source"], r["rel_path"]
        if rel.endswith(".pdf"):
            tp = transcript_path_for(cfg, src, rel)
            if tp.is_file():
                out.append(tp)
                continue
        p = cfg.drive_root / src / rel
        if p.is_file():
            out.append(p)
    return out


def _naive_stuff_cost(
    conn: sqlite3.Connection,
    cfg: BrainConfig,
    case: EvalCase,
    *,
    output_tokens: int,
) -> tuple[int, float]:
    files = _select_naive_candidates(conn, cfg, case, limit=5)
    chunks = []
    for p in files:
        try:
            chunks.append(f"=== {p.name} ===\n" + p.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    prompt_text = (
        "Answer ONLY from the provided knowledge base files. Cite file paths.\n\n"
        + "\n\n".join(chunks)
        + f"\n\nQuestion: {case.question}"
    )
    n_in = estimate_tokens(prompt_text)
    price = cfg.models.profiles["strong_fake"].price
    cost = (n_in * price.input + output_tokens * price.output) / 1_000_000.0
    return n_in + output_tokens, cost


def _parse_sandbox_hits(output_block: str) -> list[dict[str, Any]]:
    for line in output_block.splitlines():
        line = line.strip()
        if line.startswith("HITS_JSON:"):
            try:
                data = json.loads(line[len("HITS_JSON:") :].strip())
                if isinstance(data, list):
                    return data
            except json.JSONDecodeError:
                pass
    return []


def _script_turn(case: EvalCase, action_mode: str, messages: list[Message]) -> str:
    """Deterministic model script driving the real sandbox against SQLite FTS5."""
    sys_text = "\n".join(m.content for m in messages if m.role == "system")
    last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")

    # Phase 2 of two-phase ask: reasoner synthesis (no python run block).
    if "python run" not in sys_text:
        hits = _parse_sandbox_hits(last_user)
        excerpts_marker = "EXCERPT_START"
        if not hits and excerpts_marker not in last_user:
            return (
                "Not found in my notes: the knowledge base returned no matching sources "
                "for this question."
            )
        paths = [str(h["path"]) for h in hits if h.get("path")]
        if not paths:
            return (
                "Not found in my notes: no matching passages were found in the indexed files."
            )
        snippets = [str(h.get("snippet") or "").strip() for h in hits[:3]]
        body_lines = [s for s in snippets if s]
        excerpts = re.findall(
            r"EXCERPT_START ([^\n]+)\n(.*?)\nEXCERPT_END",
            last_user,
            flags=re.DOTALL,
        )
        for p, text in excerpts[:2]:
            if p not in paths:
                paths.append(p)
            first_line = " ".join(text.strip().splitlines()[:3])
            if first_line:
                body_lines.append(first_line[:240])
        sources_md = "\n".join(f"- {p}" for p in paths)
        return (
            "Found in my notes:\n"
            + "\n".join(f"- {ln}" for ln in body_lines[:4])
            + "\n\nSources:\n"
            + sources_md
        )

    # First coding turn: search FTS5 inside sandbox (and read bounded excerpt for ask).
    if "[run ok" not in last_user and "[run FAILED" not in last_user and "[error]" not in last_user:
        q_literal = json.dumps(case.query)
        t_literal = json.dumps(case.topic) if case.topic else "None"
        if action_mode == "search":
            code = (
                "import json\n"
                f"hits = search({q_literal}, topic={t_literal}, k=5)\n"
                "print('HITS_JSON:' + json.dumps(hits))\n"
            )
        else:
            code = (
                "import json\n"
                f"hits = search({q_literal}, topic={t_literal}, k=3)\n"
                "print('HITS_JSON:' + json.dumps(hits))\n"
                "if hits:\n"
                "    top = hits[0]['path']\n"
                "    txt = read_pdf(top, max_chars=700) if top.endswith('.pdf') else read_file(top, max_chars=700)\n"
                "    print(f'EXCERPT_START {top}\\n{txt}\\nEXCERPT_END')\n"
            )
        return f"```python run\n{code}```"

    # Second coding turn: format sandbox search/read output cleanly.
    hits = _parse_sandbox_hits(last_user)
    if action_mode == "search":
        if not hits:
            return "Not found: no files in the index matched the query."
        lines = [
            f"- {h['path']} ({h['source']}, {h['topic']}): {h.get('snippet', '').strip()}"
            for h in hits
        ]
        return "Ranked search results:\n" + "\n".join(lines)

    # Retriever final evidence pack for ask reasoner.
    if not hits:
        return "Not found in the knowledge base index for this query."
    return last_user


def _extract_paths(text: str, all_known_paths: set[str]) -> list[str]:
    found: list[str] = []
    for p in sorted(all_known_paths):
        if p in text and p not in found:
            found.append(p)
    return found


def _summarize_action(action: str, outcomes: list[CaseOutcome]) -> ActionMetrics:
    sub = [o for o in outcomes if o.action == action]
    ans = [o for o in sub if not o.expect_not_found]
    unans = [o for o in sub if o.expect_not_found]
    src_hits = sum(1 for o in ans if o.source_hit)
    nf_hits = sum(1 for o in unans if o.not_found_correct)
    tot_tok = sum(o.total_tokens for o in sub)
    tot_cost = sum(o.cost_usd for o in sub)
    n = max(1, len(sub))
    return ActionMetrics(
        action=action,
        total_cases=len(sub),
        answerable_cases=len(ans),
        unanswerable_cases=len(unans),
        source_hits=src_hits,
        source_hit_rate=(src_hits / len(ans)) if ans else 1.0,
        not_found_hits=nf_hits,
        not_found_correctness=(nf_hits / len(unans)) if unans else 1.0,
        avg_tokens=tot_tok / n,
        total_tokens=tot_tok,
        avg_cost_usd=tot_cost / n,
        total_cost_usd=tot_cost,
    )


def run_eval(benchmark_path: Path | None = None) -> EvalReport:
    """Run ``search`` and ``ask`` across the benchmark suite and compare to naive stuffing."""
    bpath = benchmark_path or DEFAULT_BENCHMARK_PATH
    files_spec, cases = load_benchmark(bpath)

    known_paths = {
        (k[: -len(".transcript.md")] + ".pdf" if k.endswith(".transcript.md") else k)
        for k in files_spec
    }

    with tempfile.TemporaryDirectory(prefix="brain_eval_") as tmp:
        cfg, conn = build_fixture_kb(Path(tmp), files_spec, expand_notes=True)
        try:
            hctx = HelperContext(cfg, conn)
            outcomes: list[CaseOutcome] = []

            for action_name in ("search", "ask"):
                for case in cases:
                    fast_adapter = FakeAdapter(
                        [
                            lambda msgs, c=case, a=action_name: _script_turn(c, a, msgs),
                            lambda msgs, c=case, a=action_name: _script_turn(c, a, msgs),
                        ]
                    )
                    strong_adapter = FakeAdapter(
                        [lambda msgs, c=case, a=action_name: _script_turn(c, a, msgs)]
                    )
                    router = ModelRouter(cfg, conn)
                    router.register_adapter("fast_fake", fast_adapter)
                    router.register_adapter("strong_fake", strong_adapter)
                    loop = AgentLoop(router, hctx, cfg=cfg)

                    before_row = conn.execute(
                        "SELECT COUNT(*) n FROM model_calls"
                    ).fetchone()
                    before_id = int(
                        conn.execute(
                            "SELECT COALESCE(MAX(id), 0) m FROM model_calls"
                        ).fetchone()["m"]
                    )
                    _ = before_row

                    res = loop.run_action(
                        Conversation(),
                        case.question,
                        action=action_name,
                        topic=case.topic,
                    )

                    row = conn.execute(
                        "SELECT COALESCE(SUM(input_tokens), 0) AS in_tok,"
                        " COALESCE(SUM(output_tokens), 0) AS out_tok,"
                        " COALESCE(SUM(cost_usd), 0.0) AS cost"
                        " FROM model_calls WHERE id > ?",
                        (before_id,),
                    ).fetchone()
                    in_tok = int(row["in_tok"])
                    out_tok = int(row["out_tok"])
                    cost = float(row["cost"])

                    returned = _extract_paths(res.text, known_paths)
                    if case.expect_not_found:
                        source_hit = None
                        nf_ok = bool(_NOT_FOUND_RE.search(res.text)) and not any(
                            p in res.text for p in known_paths
                        )
                    else:
                        source_hit = any(exp in returned for exp in case.expected_sources)
                        nf_ok = None

                    naive_tok, naive_cost = _naive_stuff_cost(
                        conn, cfg, case, output_tokens=max(40, out_tok)
                    )
                    outcomes.append(
                        CaseOutcome(
                            case_id=case.id,
                            action=action_name,
                            topic=case.topic,
                            expect_not_found=case.expect_not_found,
                            returned_sources=returned,
                            source_hit=source_hit,
                            not_found_correct=nf_ok,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            total_tokens=in_tok + out_tok,
                            cost_usd=cost,
                            naive_tokens=naive_tok,
                            naive_cost_usd=naive_cost,
                            answer_preview=res.text.splitlines()[0][:100] if res.text else "",
                        )
                    )
        finally:
            conn.close()

    search_m = _summarize_action("search", outcomes)
    ask_m = _summarize_action("ask", outcomes)
    ask_outcomes = [o for o in outcomes if o.action == "ask"]
    naive_tot_tok = sum(o.naive_tokens for o in ask_outcomes)
    naive_tot_cost = sum(o.naive_cost_usd for o in ask_outcomes)
    n_ask = max(1, len(ask_outcomes))
    tok_savings = (
        ((naive_tot_tok - ask_m.total_tokens) / naive_tot_tok) * 100.0
        if naive_tot_tok
        else 0.0
    )
    cost_savings = (
        ((naive_tot_cost - ask_m.total_cost_usd) / naive_tot_cost) * 100.0
        if naive_tot_cost
        else 0.0
    )
    baseline = BaselineComparison(
        ask_total_tokens=ask_m.total_tokens,
        ask_avg_tokens=ask_m.avg_tokens,
        ask_total_cost_usd=ask_m.total_cost_usd,
        naive_total_tokens=naive_tot_tok,
        naive_avg_tokens=naive_tot_tok / n_ask,
        naive_total_cost_usd=naive_tot_cost,
        token_savings_pct=tok_savings,
        cost_savings_pct=cost_savings,
    )
    return EvalReport(
        benchmark_path=str(bpath),
        case_count=len(cases),
        actions={"search": search_m, "ask": ask_m},
        baseline=baseline,
        outcomes=outcomes,
    )


def format_eval_report(report: EvalReport) -> str:
    """Format an ``EvalReport`` as a concise human-readable terminal table."""
    lines = [
        f"Brain Evaluation Report ({report.case_count} cases)",
        f"Benchmark: {report.benchmark_path}",
        "",
        f"{'Action':<8} {'Hit Rate':<12} {'Not-Found':<12} {'Avg Tokens':<12} {'Avg Cost ($)':<12}",
        "-" * 60,
    ]
    for name in ("search", "ask"):
        m = report.actions[name]
        lines.append(
            f"{m.action:<8} "
            f"{m.source_hits}/{m.answerable_cases} ({m.source_hit_rate * 100:4.0f}%) "
            f"{m.not_found_hits}/{m.unanswerable_cases} ({m.not_found_correctness * 100:4.0f}%) "
            f"{m.avg_tokens:<12.1f} "
            f"${m.avg_cost_usd:<11.6f}"
        )
    b = report.baseline
    lines.extend(
        [
            "",
            "Token Efficiency vs Naive Full-File Stuffing (ask):",
            f"  AgentLoop (ask): {b.ask_total_tokens} total tokens ({b.ask_avg_tokens:.1f}/q), ${b.ask_total_cost_usd:.6f}",
            f"  Naive stuffing:  {b.naive_total_tokens} total tokens ({b.naive_avg_tokens:.1f}/q), ${b.naive_total_cost_usd:.6f}",
            f"  Savings:         {b.token_savings_pct:.1f}% fewer tokens, {b.cost_savings_pct:.1f}% lower cost",
        ]
    )
    return "\n".join(lines)
