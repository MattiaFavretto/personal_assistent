import yaml

from brain.actions import ActionError, ActionRegistry
from brain.agent import AgentLoop, AgentTask, Conversation
from brain.cli import main
from brain.config import BrainConfig
from brain.config.schema import ProfileConfig
from brain.helpers import HelperContext
from brain.index import Scanner
from brain.models import FakeAdapter, ModelRouter
from brain.sessions import create_session, get_session


def _make_env(tree, tmp_path, *, retriever_script, reasoner_script, actions_dir=None):
    cfg = BrainConfig(
        drive_root=tree,
        db_path=tmp_path / "db/brain.db",
        actions_dir=actions_dir,
        models={
            "profiles": {
                "cheap": ProfileConfig(adapter="fake", model="cheap-model"),
                "strong": ProfileConfig(adapter="fake", model="strong-model"),
            },
            "roles": {
                "retriever": "cheap",
                "reasoner": "strong",
            },
        },
    )
    from brain.index import connect
    conn = connect(cfg.db_path)
    Scanner(cfg, conn).scan()
    hctx = HelperContext(cfg, conn)
    router = ModelRouter(cfg, conn)
    cheap_fake = FakeAdapter(retriever_script)
    strong_fake = FakeAdapter(reasoner_script)
    router.register_adapter("cheap", cheap_fake)
    router.register_adapter("strong", strong_fake)
    loop = AgentLoop(router, hctx)
    return cfg, conn, hctx, router, cheap_fake, strong_fake, loop


def test_builtin_registry_and_disabled_stubs():
    reg = ActionRegistry()
    enabled = reg.list()
    assert [a.id for a in enabled] == ["ask", "search"]

    all_actions = {a.id: a for a in reg.list(include_disabled=True)}
    expected_stubs = {"compare", "study", "gaps", "repo_review", "connect", "plan", "free_reason"}
    assert expected_stubs.issubset(all_actions)
    for sid in expected_stubs:
        stub = all_actions[sid]
        assert stub.enabled is False
        assert len(stub.description) > 30

    assert all_actions["free_reason"].knowledge_bound is False
    assert all_actions["study"].requires_topic is True

    import pytest
    with pytest.raises(ActionError, match="disabled"):
        reg.get("compare")
    assert reg.get("compare", allow_disabled=True).id == "compare"


def test_action_search_ranked_list_and_helper_restrictions(tree, tmp_path):
    # Scripted cheap retriever model executes search() and returns a structured ranked list
    retriever_script = [
        '```python run\nprint(search("retropropagazione"))\n```',
        (
            "1. **Path**: `obsidian/scuola/ml/reti.md`\n"
            "   - **Source**: `obsidian`\n"
            "   - **Topic**: `scuola/ml`\n"
            "   - **Reason**: Directly explains neural networks and backpropagation.\n"
            "   - **Snippet**: \"Le reti neurali apprendono tramite retropropagazione.\""
        ),
    ]
    cfg, conn, hctx, router, cheap_fake, strong_fake, loop = _make_env(
        tree, tmp_path, retriever_script=retriever_script, reasoner_script=[]
    )

    conv = Conversation()
    res = loop.run_action(conv, "retropropagazione", action="search", topic="scuola/ml")

    assert res.stop_reason == "final"
    assert "obsidian/scuola/ml/reti.md" in res.text
    assert "Source" in res.text and "Snippet" in res.text
    # search uses cheap model (retriever) in single-phase mode, strong model was never called
    assert len(cheap_fake.calls) == 2
    assert len(strong_fake.calls) == 0

    # Verify prompt restricts helpers (no read_file, no create_file) and enforces small loop limits
    sys_prompt = cheap_fake.calls[0]["messages"][0].content
    assert "search(" in sys_prompt and "read_index(" in sys_prompt
    assert "read_file(" not in sys_prompt
    assert "create_file(" not in sys_prompt


def test_disallowed_helper_blocked_in_sandbox(tree, tmp_path):
    # Model tries to call read_file inside `search` action (where read_file is disallowed)
    retriever_script = [
        '```python run\nprint(read_file("obsidian/scuola/ml/reti.md"))\n```',
        '```python run\nprint(search("reti"))\n```',
        "1. **Path**: `obsidian/scuola/ml/reti.md` — **Source**: `obsidian` — **Topic**: `scuola/ml` — **Reason**: match — **Snippet**: \"reti neurali\"",
    ]
    cfg, conn, hctx, router, cheap_fake, _, loop = _make_env(
        tree, tmp_path, retriever_script=retriever_script, reasoner_script=[]
    )
    res = loop.run_action(Conversation(), "reti", action="search")
    assert res.stop_reason == "final"
    assert res.steps[0].result["ok"] is False
    assert "NameError" in res.steps[0].result["stderr"]


def test_action_ask_two_phase_with_sources_and_not_found(tree, tmp_path):
    # Case 1: Found in KB (two-phase: cheap retriever gathers, strong reasoner answers with sources)
    retriever_script = [
        '```python run\nprint(search("gradient"))\n```',
        '```python run\nprint(read_file("drive/scuola/ml/readme.txt"))\n```',
        '- drive/scuola/ml/readme.txt (locator: line 1) : "gradient descent notes"',
    ]
    reasoner_script = [
        (
            "**Found in my notes**: Gradient descent is covered in the ML readme notes "
            "[drive/scuola/ml/readme.txt, line 1].\n\n"
            "**Silent or ambiguous in my notes**: Specific step-size schedules are not detailed.\n\n"
            "## Sources\n- `drive/scuola/ml/readme.txt` (line 1)"
        )
    ]
    cfg, conn, hctx, router, cheap_fake, strong_fake, loop = _make_env(
        tree, tmp_path, retriever_script=retriever_script, reasoner_script=reasoner_script
    )
    res = loop.run_action(Conversation(), "What do my notes say about gradient descent?", action="ask", topic="scuola/ml")
    assert res.stop_reason == "final"
    assert res.evidence is not None
    assert "## Sources" in res.text
    assert "drive/scuola/ml/readme.txt" in res.text
    assert len(cheap_fake.calls) == 3
    assert len(strong_fake.calls) == 1
    assert "Knowledge-bound rule" in strong_fake.calls[0]["messages"][0].content

    # Case 2: Not in knowledge base -> explicit not-found behavior
    retriever_nf = [
        '```python run\nprint(search("quantum entanglement"))\n```',
        "NOT FOUND: No files mention quantum entanglement. Closest material: drive/scuola/ml/readme.txt.",
    ]
    reasoner_nf = [
        (
            "Not found in the knowledge base: your notes do not contain information about quantum entanglement.\n\n"
            "Closest material found: `drive/scuola/ml/readme.txt` (ML notes).\n\n"
            "## Sources\n- None (not found in knowledge base)"
        )
    ]
    cheap_fake.script = retriever_nf
    strong_fake.script = reasoner_nf
    res_nf = loop.run_action(Conversation(), "Explain quantum entanglement from my notes.", action="ask")
    assert "not found" in res_nf.text.lower()
    assert "## Sources" in res_nf.text


def test_drop_new_action_file_appears_in_cli_actions_list_and_runs(tree, tmp_path, capsys):
    custom_dir = tmp_path / "custom_actions"
    custom_dir.mkdir()
    cfg_path = tmp_path / "brain.config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "drive_root": str(tree),
            "db_path": str(tmp_path / "db/b.db"),
            "actions_dir": str(custom_dir),
            "models": {
                "profiles": {
                    "mock": {"adapter": "fake", "script": ["TLDR: Neural network notes."]}
                },
                "roles": {"reasoner": "mock", "retriever": "mock"},
            },
        })
    )

    # Before dropping the file: only ask & search are enabled
    assert main(["-c", str(cfg_path), "actions", "list"]) == 0
    out_before = capsys.readouterr().out
    assert "tldr" not in out_before
    assert "search" in out_before and "ask" in out_before

    # Drop a brand new YAML file into custom_dir — zero core code edits!
    (custom_dir / "tldr.yaml").write_text(
        yaml.safe_dump({
            "id": "tldr",
            "name": "TLDR",
            "description": "Give a one-sentence summary of notes on a topic.",
            "enabled": True,
            "loop_mode": "single",
            "knowledge_bound": True,
            "requires_topic": True,
            "system_prompt": "Summarize the notes in {topic} in one sentence.",
        })
    )

    assert main(["-c", str(cfg_path), "actions", "list"]) == 0
    out_after = capsys.readouterr().out
    assert "tldr" in out_after

    # --all shows disabled stubs too
    assert main(["-c", str(cfg_path), "actions", "list", "--all"]) == 0
    out_all = capsys.readouterr().out
    for stub in ("compare", "study", "gaps", "repo_review", "connect", "plan", "free_reason"):
        assert stub in out_all

    # Running it without required topic fails cleanly
    assert main(["-c", str(cfg_path), "actions", "run", "tldr", "summarize"]) == 1
    assert "requires a topic" in capsys.readouterr().err

    # Running it with topic succeeds
    assert main(["-c", str(cfg_path), "actions", "run", "tldr", "summarize", "--topic", "scuola/ml"]) == 0
    assert "TLDR: Neural network notes." in capsys.readouterr().out


def test_session_stores_chosen_action(tree, tmp_path):
    cfg, conn, hctx, router, cheap_fake, strong_fake, loop = _make_env(
        tree,
        tmp_path,
        retriever_script=["1. **Path**: `drive/scuola/ml/readme.txt`"],
        reasoner_script=["Evidence pack", "Answer [drive/scuola/ml/readme.txt]\n\n## Sources\n- drive/scuola/ml/readme.txt"],
    )
    sess = create_session(conn, action="ask", topic="scuola/ml", title="ML study")
    assert get_session(conn, sess.id).action == "ask"

    loop.ask(Conversation(), "gradient", AgentTask(action="search", topic="scuola/ml", session_id=sess.id))
    assert get_session(conn, sess.id).action == "search"
