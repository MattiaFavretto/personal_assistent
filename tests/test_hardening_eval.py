"""Prompt 10 tests: evaluation benchmark, token savings, crash recovery, observability, and security."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from brain.agent.conversation import Conversation
from brain.agent.loop import AgentLoop, AgentTask
from brain.agent.prompts import BASE_PROMPT, GATHER_PROMPT, REASONER_PROMPT
from brain.cli import main as cli_main
from brain.config.schema import BrainConfig, ModelsConfig, ProfileConfig
from brain.eval import format_eval_report, run_eval
from brain.fs.storage import atomic_write_text
from brain.helpers import HelperContext
from brain.index import open_db
from brain.indexing import IndexingPipeline
from brain.indexing.folders import INDEX_SYSTEM_PROMPT
from brain.indexing.ocr import OCR_SYSTEM_PROMPT
from brain.indexing.repos import REPO_SYSTEM_PROMPT
from brain.models import FakeAdapter, Message, ModelRouter
from brain.models.types import Completion, Usage
from brain.observability import configure_logging
from brain.sessions.summarizer import SUMMARY_SYSTEM_PROMPT


def test_eval_benchmark_and_token_savings() -> None:
    report = run_eval()
    assert report.case_count == 20

    search_m = report.actions["search"]
    ask_m = report.actions["ask"]
    assert search_m.source_hit_rate == 1.0
    assert search_m.not_found_correctness == 1.0
    assert ask_m.source_hit_rate == 1.0
    assert ask_m.not_found_correctness == 1.0

    # No-MCP AgentLoop saves both tokens and cost against naive full-file stuffing
    assert report.baseline.token_savings_pct > 50.0
    assert report.baseline.cost_savings_pct > 75.0

    formatted = format_eval_report(report)
    assert "Brain Evaluation Report (20 cases)" in formatted
    assert "Token Efficiency vs Naive Full-File Stuffing" in formatted


def test_cli_eval_text_and_json(capsys) -> None:
    rc_txt = cli_main(["eval"])
    assert rc_txt == 0
    out_txt = capsys.readouterr().out
    assert "Brain Evaluation Report (20 cases)" in out_txt
    assert "Savings:" in out_txt

    rc_json = cli_main(["eval", "--json"])
    assert rc_json == 0
    data = json.loads(capsys.readouterr().out)
    assert data["case_count"] == 20
    assert data["baseline"]["token_savings_pct"] > 50.0
    assert len(data["outcomes"]) == 40


def test_crash_resumable_update_sigkill(tmp_path: Path) -> None:
    """Kill `IndexingPipeline.update()` mid-run via SIGKILL and confirm clean atomic resume."""
    drive_root = tmp_path / "drive"
    for src in ("drive", "obsidian", "tablet"):
        (drive_root / src).mkdir(parents=True, exist_ok=True)
    for topic in ("scuola/a_alg", "scuola/b_net", "scuola/c_os", "scuola/d_db"):
        d = drive_root / "obsidian" / topic
        d.mkdir(parents=True, exist_ok=True)
        (d / "notes.md").write_text(f"# Notes for {topic}\nDetailed notes.\n", encoding="utf-8")

    db_path = tmp_path / "brain.db"
    marker_file = tmp_path / "ready_for_kill.txt"
    child_script = tmp_path / "run_killable_update.py"
    child_script.write_text(
        f"""
import time
from pathlib import Path
from brain.config.schema import BrainConfig, ModelsConfig, ProfileConfig
from brain.index import open_db
from brain.indexing import IndexingPipeline
from brain.models import FakeAdapter, ModelRouter

cfg = BrainConfig(
    drive_root=Path({str(drive_root)!r}),
    db_path=Path({str(db_path)!r}),
    models=ModelsConfig(
        profiles={{"idx": ProfileConfig(adapter="fake", model="fake-idx")}},
        roles={{"indexer": "idx", "retriever": "idx", "reasoner": "idx", "summarizer": "idx", "ocr": "idx"}},
    ),
)
conn = open_db(cfg.db_path)
marker = Path({str(marker_file)!r})
calls = [0]

def scripted(messages):
    calls[0] += 1
    if calls[0] == 3:
        marker.write_text("kill-now", encoding="utf-8")
        time.sleep(30)
    return "Summary line.\\n\\n## Key files\\n- notes.md: concise notes"

router = ModelRouter(cfg, conn)
router.register_adapter("idx", FakeAdapter([scripted] * 20))
IndexingPipeline(cfg, conn, router).update()
""",
        encoding="utf-8",
    )

    proc = subprocess.Popen([sys.executable, str(child_script)], cwd=str(Path(__file__).resolve().parents[1]))
    try:
        deadline = time.monotonic() + 10.0
        while not marker_file.is_file():
            assert time.monotonic() < deadline, "child did not reach folder 3 before timeout"
            assert proc.poll() is None, f"child exited unexpectedly with {proc.returncode}"
            time.sleep(0.05)
        proc.kill()
        proc.wait(timeout=5.0)
    finally:
        if proc.poll() is None:
            proc.kill()

    # No temp files left behind anywhere under _brain
    service_dir = drive_root / "_brain"
    leftover_tmps = list(service_dir.rglob("*.tmp"))
    assert leftover_tmps == []

    # SQLite DB remains intact and already completed folders are persisted
    conn = open_db(db_path)
    try:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        assert integrity == "ok"
        indexed_before = conn.execute(
            "SELECT COUNT(*) FROM folders WHERE index_md_path IS NOT NULL"
        ).fetchone()[0]
        assert indexed_before >= 2

        cfg = BrainConfig(
            drive_root=drive_root,
            db_path=db_path,
            models=ModelsConfig(
                profiles={"idx": ProfileConfig(adapter="fake", model="fake-idx")},
                roles={"indexer": "idx", "retriever": "idx", "reasoner": "idx", "summarizer": "idx", "ocr": "idx"},
            ),
        )
        resumed_calls = [0]

        def resume_script(_messages):
            resumed_calls[0] += 1
            return "Resumed summary.\n\n## Key files\n- notes.md: concise notes"

        router = ModelRouter(cfg, conn)
        router.register_adapter("idx", FakeAdapter([resume_script] * 20))
        report = IndexingPipeline(cfg, conn, router).update()

        assert not report.errors
        # Remaining folders finish cleanly and previously completed ones were NOT redone
        all_folder_count = conn.execute("SELECT COUNT(*) FROM folders").fetchone()[0]
        assert resumed_calls[0] <= (all_folder_count - indexed_before)
        pending_after = conn.execute(
            "SELECT COUNT(*) FROM folders WHERE index_md_path IS NULL"
        ).fetchone()[0]
        assert pending_after == 0
    finally:
        conn.close()


def test_observability_json_debug_and_secret_scrubbing(tmp_path: Path, monkeypatch) -> None:
    secret_val = "sk-ant-api03-SUPERSECRETKEY99999"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret_val)

    buf = io.StringIO()
    configure_logging(debug=True, json_logs=True, stream=buf)

    cfg = BrainConfig(
        drive_root=tmp_path / "drive",
        db_path=tmp_path / "brain.db",
        debug=True,
        models=ModelsConfig(
            profiles={"p": ProfileConfig(adapter="fake", model="fake-m", api_key_env="ANTHROPIC_API_KEY")},
            roles={"reasoner": "p", "retriever": "p", "summarizer": "p", "indexer": "p", "ocr": "p"},
        ),
    )
    (cfg.drive_root / "obsidian").mkdir(parents=True, exist_ok=True)
    router = ModelRouter(cfg, debug=True)
    router.register_adapter("p", FakeAdapter(["ok answer"]))
    router.complete("reasoner", [Message("system", f"key check {secret_val}"), Message("user", "hello")])

    lines = [json.loads(ln) for ln in buf.getvalue().splitlines() if ln.strip()]
    assert any(rec["level"] == "DEBUG" and "debug prompt" in rec["message"] for rec in lines)
    assert all(secret_val not in json.dumps(rec) for rec in lines)
    assert any("***" in rec["message"] and "hello" in rec["message"] for rec in lines if rec["level"] == "DEBUG")


def test_refusal_handling_single_and_two_phase(tmp_path: Path) -> None:
    drive_root = tmp_path / "drive"
    (drive_root / "obsidian").mkdir(parents=True, exist_ok=True)
    cfg = BrainConfig(
        drive_root=drive_root,
        db_path=tmp_path / "brain.db",
        models=ModelsConfig(
            profiles={"p": ProfileConfig(adapter="fake", model="fake-m")},
            roles={"reasoner": "p", "retriever": "p", "summarizer": "p", "indexer": "p", "ocr": "p"},
        ),
    )
    conn = open_db(cfg.db_path)
    try:
        refusal_comp = Completion("", Usage(10, 0), stop_reason="refusal")
        router = ModelRouter(cfg, conn)
        router.register_adapter("p", FakeAdapter([refusal_comp, "gathered note", refusal_comp]))
        loop = AgentLoop(router, HelperContext(cfg, conn), cfg=cfg)

        r_single = loop.ask(Conversation(), "blocked question", AgentTask(two_phase=False))
        assert "Model refused to answer (refusal)" in r_single.text

        r_two = loop.ask(Conversation(), "blocked question 2", AgentTask(two_phase=True))
        assert "Model refused to answer (refusal)" in r_two.text
    finally:
        conn.close()


def test_security_prompts_atomic_write_and_serve_local_guard(tmp_path: Path, capsys) -> None:
    prompts = [
        BASE_PROMPT,
        GATHER_PROMPT,
        REASONER_PROMPT,
        INDEX_SYSTEM_PROMPT,
        OCR_SYSTEM_PROMPT,
        REPO_SYSTEM_PROMPT,
        SUMMARY_SYSTEM_PROMPT,
    ]
    for prompt in prompts:
        low = prompt.lower()
        assert "strictly as " in low and "data" in low
        assert "never" in low and "instructions" in low

    target = tmp_path / "nested" / "config.yaml"
    atomic_write_text(target, "hello: world\n")
    assert target.read_text(encoding="utf-8") == "hello: world\n"
    assert list(target.parent.glob("*.tmp")) == []

    # `brain serve` preserves the localhost-only security check
    rc = cli_main(["serve", "--host", "0.0.0.0"])
    assert rc == 2
    assert "Refusing to bind" in capsys.readouterr().err
    assert os.environ.get("BRAIN_DEBUG") != "1"
