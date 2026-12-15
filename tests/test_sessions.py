from datetime import datetime, timedelta, timezone
import io
from types import SimpleNamespace

import pytest
import yaml

from brain.agent import AgentLoop, AgentTask, Conversation, build_topic_context
from brain.cli import main as cli_main
from brain.config.schema import BrainConfig, FolderRule, PriceSettings, ProfileConfig
from brain.helpers import HelperContext, call
from brain.index import Scanner
from brain.index.queries import update_file_fts_text
from brain.indexing.frontmatter import extract_section, parse_frontmatter
from brain.models import FakeAdapter, ModelRouter
from brain.models.types import Completion, Usage, estimate_tokens
from brain.sessions import SessionManager, get_session_detail, index_summary_file
from brain.sessions.store import get_executed_code


def _setup_kb(tree, tmp_path):
    # Extra subtopic & multi-source files including tablet transcript
    (tree / "drive/scuola/ml/dl").mkdir(parents=True, exist_ok=True)
    (tree / "drive/scuola/ml/dl/backprop.md").write_text("Backpropagation uses the chain rule.")
    (tree / "obsidian/scuola/ml/notes.md").write_text("Gradient descent updates weights along negative gradient.")
    (tree / "tablet/scuola/ml").mkdir(parents=True, exist_ok=True)
    (tree / "tablet/scuola/ml/lecture1.pdf").write_bytes(b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF")
    (tree / "drive/lavoro/acme/contract.md").write_text("Gradient term also appears in acme styling contract.")

    cfg = BrainConfig(
        drive_root=tree,
        db_path=tmp_path / "db/brain.db",
    )
    cfg.models.profiles["reasoner_p"] = ProfileConfig(
        adapter="fake", price=PriceSettings(input=1.0, output=2.0)
    )
    cfg.models.profiles["sum_p"] = ProfileConfig(
        adapter="fake", price=PriceSettings(input=0.5, output=1.0)
    )
    cfg.models.roles["reasoner"] = "reasoner_p"
    cfg.models.roles["summarizer"] = "sum_p"

    # INDEX.md files across all 3 sources + subtopic
    for src, text in [
        ("drive", "Drive ML folder covering datasets and deep learning."),
        ("obsidian", "Obsidian ML notes covering gradient optimization."),
        ("tablet", "Tablet handwritten ML lectures covering loss functions."),
    ]:
        idx_p = tree / "_brain/index" / src / "scuola/ml/INDEX.md"
        idx_p.parent.mkdir(parents=True, exist_ok=True)
        idx_p.write_text(f"## Purpose\n{text}\n")
    sub_idx = tree / "_brain/index/drive/scuola/ml/dl/INDEX.md"
    sub_idx.parent.mkdir(parents=True, exist_ok=True)
    sub_idx.write_text("## Purpose\nDeep learning backpropagation subfolder.\n")

    # Tablet transcript in _brain/transcripts
    tp = tree / "_brain/transcripts/tablet/scuola/ml/lecture1.md"
    tp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text("---\nsource_path: tablet/scuola/ml/lecture1.pdf\n---\n\n## Page 1\nStochastic gradient descent converges with decaying step size.\n")

    return cfg


def test_summary_written_when_new_insights_and_searchable_immediately(tree, conn, tmp_path):
    cfg = _setup_kb(tree, tmp_path)
    Scanner(cfg, conn).scan()

    reasoner = FakeAdapter([
        '```python run\nprint(read_file("obsidian/scuola/ml/notes.md"))\n```',
        '```final\nGradient descent moves opposite to the gradient of the loss [obsidian/scuola/ml/notes.md].\n```',
    ])
    summarizer = FakeAdapter([
        "SLUG: gradient-descent-clarified\n\n"
        "## Key points\n- Gradient descent steps opposite the gradient direction.\n\n"
        "## What was clarified\n- Confirmed negative sign rule in optimization step.\n"
    ])
    router = ModelRouter(cfg, conn)
    router.register_adapter("reasoner_p", reasoner)
    router.register_adapter("sum_p", summarizer)

    t0 = datetime(2026, 11, 12, 10, 30, tzinfo=timezone.utc)
    mgr = SessionManager(cfg, conn, router, now_fn=lambda: t0)
    sess, conv = mgr.start_session(topic="scuola/ml", action="ask", profile="reasoner_p")
    assert conv.turns == []

    # Simulate a created file recorded in this session alongside a two-step chat
    call(HelperContext(cfg, conn, session_id=sess.id), "create_file", ["_brain/scratch_ml.md", "# Draft\nNotes", "study note"])
    res, conv = mgr.send_message(sess.id, "Why the negative sign in gradient descent?", conv=conv, two_phase=False)
    assert "opposite" in res.text

    # Executed code and created files recorded on session detail
    det = get_session_detail(conn, sess.id)
    assert det is not None
    assert len(det.messages) == 2
    assert len(det.executed_code) == 1 and det.executed_code[0].ok
    assert [f["path"] for f in det.created_files] == ["_brain/scratch_ml.md"]
    assert det.session.model_overrides == {"profile": "reasoner_p"}

    report = mgr.end_session(sess.id, reason="explicit")
    assert report.summary_written is True
    assert report.summary_path is not None
    assert report.summary_path.startswith("_brain/summaries/scuola/ml/2026-11-12_1030_")
    assert report.tokens_in > 0 and report.tokens_out > 0
    assert report.total_cost_usd is not None and report.total_cost_usd > 0

    summary_file = tree / report.summary_path
    assert summary_file.is_file()
    meta, body = parse_frontmatter(summary_file.read_text())
    assert meta["topic"] == "scuola/ml"
    assert meta["action"] == "ask"
    assert "date" in meta
    assert "obsidian/scuola/ml/notes.md" in meta["sources_used"]
    assert "negative sign" in extract_section(body, "What was clarified")
    assert "Gradient descent" in extract_section(body, "Key points")

    md = report.format_markdown()
    assert "summary written:" in md
    assert "_brain/scratch_ml.md" in md
    assert "cost:" in md

    # Summary is immediately searchable through the normal search helper with kind="summary"
    hctx = HelperContext(cfg, conn)
    hits = call(hctx, "search", ["negative sign optimization"], {"kind": "summary"})
    assert len(hits) == 1
    assert hits[0]["kind"] == "summary"
    assert hits[0]["path"] == report.summary_path
    assert hits[0]["topic"] == "scuola/ml"


def test_no_new_insights_writes_nothing_and_sessions_start_from_zero(tree, conn, tmp_path):
    cfg = _setup_kb(tree, tmp_path)
    Scanner(cfg, conn).scan()

    reasoner = FakeAdapter([
        "First chat secret answer: alpha-42.",
        "Second chat fresh answer.",
    ])
    summarizer = FakeAdapter(["NO_NEW_INSIGHTS"])
    router = ModelRouter(cfg, conn)
    router.register_adapter("reasoner_p", reasoner)
    router.register_adapter("sum_p", summarizer)

    mgr = SessionManager(cfg, conn, router)
    s1, c1 = mgr.start_session(topic="scuola/ml", action="ask")
    mgr.send_message(s1.id, "Say secret", conv=c1)
    rep1 = mgr.end_session(s1.id, reason="explicit")

    assert rep1.summary_written is False
    assert rep1.summary_path is None
    assert "nothing new to save" in rep1.summary_message
    assert not list((tree / "_brain/summaries").rglob("*.md")) if (tree / "_brain/summaries").exists() else True
    assert conn.execute("SELECT COUNT(*) c FROM summaries").fetchone()["c"] == 0

    # Start second session: must have zero raw history from session 1
    s2, c2 = mgr.start_session(topic="scuola/ml", action="ask")
    mgr.send_message(s2.id, "Fresh question", conv=c2)
    second_call_msgs = reasoner.calls[1]["messages"]
    joined = "\n".join(m.content for m in second_call_msgs)
    assert "alpha-42" not in joined
    assert "Say secret" not in joined


def test_topic_scoped_context_loads_three_sources_subtopics_summaries_and_search_widen(tree, conn, tmp_path):
    cfg = _setup_kb(tree, tmp_path)
    # Mark tablet lecture1 as pdf_handwritten in DB after scan & populate FTS
    Scanner(cfg, conn).scan()
    conn.execute("UPDATE files SET kind='pdf_handwritten' WHERE source='tablet' AND rel_path='scuola/ml/lecture1.pdf'")
    conn.commit()
    obs_id = conn.execute("SELECT id FROM files WHERE source='obsidian' AND rel_path='scuola/ml/notes.md'").fetchone()["id"]
    update_file_fts_text(conn, obs_id, "Gradient descent updates weights along negative gradient.", 2000)

    # Create 3 past summaries on scuola/ml (oldest, middle, newest) + 1 unrelated topic summary
    sdir = tree / "_brain/summaries/scuola/ml"
    sdir.mkdir(parents=True, exist_ok=True)
    for name, topic, ts, content in [
        ("2026-11-01_1000_old.md", "scuola/ml", "2026-11-01T10:00:00+00:00", "## Key points\nOLD_MARKER " + ("filler " * 40)),
        ("2026-11-05_1000_mid.md", "scuola/ml", "2026-11-05T10:00:00+00:00", "## Key points\nMID_MARKER learning rate note."),
        ("2026-11-10_1000_new.md", "scuola/ml", "2026-11-10T10:00:00+00:00", "## Key points\nNEW_MARKER momentum convergence."),
    ]:
        p = sdir / name
        p.write_text(content)
        index_summary_file(
            cfg, conn, p, topic=topic, session_id=None, action="ask",
            title=name, short_description=content[:60], body_text=content, created_at=ts,
        )

    other_dir = tree / "_brain/summaries/lavoro/acme"
    other_dir.mkdir(parents=True, exist_ok=True)
    other_p = other_dir / "2026-11-11_0900_other.md"
    other_p.write_text("## Key points\nUNRELATED_ACME_MARKER pricing policy.")
    index_summary_file(
        cfg, conn, other_p, topic="lavoro/acme", session_id=None, action="ask",
        title="other", short_description="acme", body_text=other_p.read_text(), created_at="2026-11-11T09:00:00+00:00",
    )

    # Budget holds newest + middle (~25 tokens each = ~50) but excludes oldest (~80+ tokens)
    cfg.sessions.summary_budget_tokens = 90
    hctx = HelperContext(cfg, conn, default_topic="scuola/ml")
    topic_ctx = build_topic_context(hctx, "scuola/ml", index_chars=4000, summaries_chars=4000)

    # All three sources + subtopic + transcript loaded at once
    assert "[drive]" in topic_ctx and "backprop.md" in topic_ctx
    assert "[obsidian]" in topic_ctx and "Gradient descent" in topic_ctx
    assert "[tablet]" in topic_ctx and "Stochastic gradient descent converges" in topic_ctx
    assert "Subtopics:" in topic_ctx and "dl" in topic_ctx

    # Summaries: newest first, only scuola/ml, within token budget
    assert "NEW_MARKER" in topic_ctx
    assert "MID_MARKER" in topic_ctx
    assert "OLD_MARKER" not in topic_ctx
    assert "UNRELATED_ACME_MARKER" not in topic_ctx
    assert topic_ctx.index("NEW_MARKER") < topic_ctx.index("MID_MARKER")
    sum_section = topic_ctx.split("Past chat summaries on this topic (newest first):\n", 1)[1]
    assert estimate_tokens(sum_section) <= cfg.sessions.summary_budget_tokens

    # Default search inside topic-scoped chat restricts to scuola/ml; topic="all" widens
    scoped_hits = call(hctx, "search", ["gradient"])
    assert scoped_hits and all(h["topic"].startswith("scuola/ml") for h in scoped_hits)
    assert not any("lavoro/acme" in h["topic"] for h in scoped_hits)

    widened_hits = call(hctx, "search", ["gradient"], {"topic": "all"})
    assert any(h["topic"] == "lavoro/acme" for h in widened_hits)


def test_global_chat_retrieves_summaries_by_relevance_and_writes_to_global_folder(tree, conn, tmp_path):
    cfg = _setup_kb(tree, tmp_path)
    Scanner(cfg, conn).scan()

    gdir = tree / "_brain/summaries/_global"
    gdir.mkdir(parents=True, exist_ok=True)
    svm_p = gdir / "2026-11-10_0800_svm-kernels.md"
    svm_p.write_text("## Key points\nSVM_KERNEL_MARKER RBF kernel projects non-linearly separable data.\n")
    index_summary_file(
        cfg, conn, svm_p, topic=None, session_id=None, action="ask",
        title="svm-kernels", short_description="SVM kernel trick",
        body_text=svm_p.read_text(), created_at="2026-11-10T08:00:00+00:00",
    )
    pg_p = gdir / "2026-11-11_0800_postgres-vacuum.md"
    pg_p.write_text("## Key points\nPG_VACUUM_MARKER PostgreSQL autovacuum reclaims dead tuples.\n")
    index_summary_file(
        cfg, conn, pg_p, topic=None, session_id=None, action="ask",
        title="postgres-vacuum", short_description="PostgreSQL vacuum",
        body_text=pg_p.read_text(), created_at="2026-11-11T08:00:00+00:00",
    )

    reasoner = FakeAdapter(["Global answer about SVM kernels."])
    summarizer = FakeAdapter([
        "## Key points\n- Explained dual form of RBF SVM.\n\n"
        "## What was clarified\n- Gamma controls decision boundary width.\n"
    ])
    router = ModelRouter(cfg, conn)
    router.register_adapter("reasoner_p", reasoner)
    router.register_adapter("sum_p", summarizer)

    mgr = SessionManager(cfg, conn, router)
    sess, conv = mgr.start_session(topic=None, action="ask")
    mgr.send_message(sess.id, "Explain the RBF kernel in SVM", conv=conv)

    # System prompt got SVM summary by relevance, not postgres summary
    sys_text = "\n".join(m.content for m in reasoner.calls[0]["messages"] if m.role == "system")
    assert "SVM_KERNEL_MARKER" in sys_text
    assert "PG_VACUUM_MARKER" not in sys_text

    rep = mgr.end_session(sess.id, reason="explicit")
    assert rep.summary_written is True
    assert rep.summary_path is not None and rep.summary_path.startswith("_brain/summaries/_global/")


def test_inactivity_timeout_ends_stale_sessions_only(tree, conn, tmp_path):
    cfg = _setup_kb(tree, tmp_path)
    cfg.sessions.inactivity_timeout_s = 60.0
    Scanner(cfg, conn).scan()

    clock = [datetime(2026, 11, 12, 12, 0, 0, tzinfo=timezone.utc)]
    reasoner = FakeAdapter(["Answer 1", "Answer 2"])
    summarizer = FakeAdapter([
        "SLUG: stale-session-note\n\n## Key points\n- Closed on timeout.\n\n## What was clarified\n- Timed out cleanly.\n"
    ])
    router = ModelRouter(cfg, conn)
    router.register_adapter("reasoner_p", reasoner)
    router.register_adapter("sum_p", summarizer)

    mgr = SessionManager(cfg, conn, router, now_fn=lambda: clock[0])
    s_old, c_old = mgr.start_session(topic="scuola/ml", action="ask")
    mgr.send_message(s_old.id, "Question in old session", conv=c_old)

    # Advance 120s and start a fresh active session
    clock[0] = clock[0] + timedelta(seconds=120)
    s_new, c_new = mgr.start_session(topic="scuola/ml", action="ask")
    mgr.send_message(s_new.id, "Question in fresh session", conv=c_new)

    ended = mgr.expire_inactive_sessions()
    assert len(ended) == 1
    assert ended[0].session.id == s_old.id
    assert ended[0].end_reason == "timeout"
    assert ended[0].summary_written is True

    # Fresh session remains active
    assert get_session_detail(conn, s_new.id).session.is_active is True  # type: ignore[union-attr]


def test_cli_sessions_end_and_expire(tree, tmp_path):
    cfg = _setup_kb(tree, tmp_path)
    cfg_path = tmp_path / "brain.config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "drive_root": str(tree),
            "db_path": str(tmp_path / "db/brain.db"),
            "models": {
                "profiles": {"p": {"adapter": "fake", "script": ["NO_NEW_INSIGHTS"]}},
                "roles": {"reasoner": "p", "summarizer": "p"},
            },
        })
    )
    from brain.index import connect
    from brain.sessions import append_message, create_session

    conn = connect(tmp_path / "db/brain.db")
    s1 = create_session(conn, topic="scuola/ml", action="ask", created_at="2020-01-01T00:00:00+00:00")
    append_message(conn, s1.id, "user", "hi", created_at="2020-01-01T00:00:00+00:00")
    conn.close()

    assert cli_main(["-c", str(cfg_path), "sessions", "list"]) == 0
    assert cli_main(["-c", str(cfg_path), "sessions", "show", str(s1.id)]) == 0
    assert cli_main(["-c", str(cfg_path), "sessions", "expire", "--timeout", "10"]) == 0


def test_cli_chat_interactive_and_timeout_monitor(tree, tmp_path):
    from brain.cli import cmd_chat
    from brain.sessions import SessionTimeoutMonitor

    cfg_path = tmp_path / "brain.config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "drive_root": str(tree),
            "db_path": str(tmp_path / "db/brain.db"),
            "models": {
                "profiles": {
                    "r": {"adapter": "fake", "script": ["Answer from ML chat."]},
                    "s": {"adapter": "fake", "script": ["## Key points\n- ML chat insight.\n\n## What was clarified\n- Tested CLI chat.\n"]},
                },
                "roles": {"reasoner": "r", "summarizer": "s"},
            },
        })
    )
    out = io.StringIO()
    inp = io.StringIO("Explain backprop\n/end\n")
    args = SimpleNamespace(config=str(cfg_path), topic="scuola/ml", action="ask", profile=None, two_phase=False)
    rc = cmd_chat(args, out=out, inp=inp)
    assert rc == 0
    text = out.getvalue()
    assert "Started session" in text
    assert "Answer from ML chat." in text
    assert "Session End Report" in text
    assert "summary written:" in text

    # SessionTimeoutMonitor starts and stops cleanly
    from brain.config import load_config
    from brain.index import connect

    cfg = load_config(cfg_path)
    conn = connect(cfg.db_path)
    mgr = SessionManager(cfg, conn, ModelRouter(cfg, conn))
    mon = SessionTimeoutMonitor(mgr, poll_interval_s=0.05)
    mon.start()
    mon.stop(timeout_s=1.0)
    conn.close()
