import json
import time

import pytest
import yaml
from fastapi.testclient import TestClient

from brain.config import BrainConfig, load_config
from brain.config.schema import PriceSettings, ProfileConfig
from brain.index import Scanner, connect
from brain.models import FakeAdapter, ModelRouter
from brain.web import create_app, validate_bind_host


def _make_app(tree, tmp_path, *, reasoner_script=(), retriever_script=(), summarizer_script=(), auth_hook=None):
    cfg_path = tmp_path / "brain.config.yaml"
    cfg_dict = {
        "drive_root": str(tree),
        "db_path": str(tmp_path / "db/brain.db"),
        "models": {
            "profiles": {
                "cheap": {"adapter": "fake", "price": {"input": 1.0, "output": 2.0}},
                "strong": {"adapter": "fake", "price": {"input": 3.0, "output": 6.0}},
            },
            "roles": {
                "retriever": "cheap",
                "reasoner": "strong",
                "summarizer": "cheap",
                "indexer": "cheap",
                "ocr": "cheap",
            },
        },
        "scheduler": {"enabled": False, "daily_time": "03:00"},
    }
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False))
    cfg = load_config(cfg_path)
    conn = connect(cfg.db_path)
    Scanner(cfg, conn).scan()

    router = ModelRouter(cfg, conn)
    router.register_adapter("strong", FakeAdapter(reasoner_script))
    router.register_adapter("cheap", FakeAdapter([*retriever_script, *summarizer_script]))

    app = create_app(cfg, conn, config_path=cfg_path, router=router, auth_hook=auth_hook)
    return app, cfg_path, conn


def _parse_sse(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events


def test_end_to_end_chat_sources_approval_end_report_and_reopen(tree, tmp_path):
    # Enable single-phase write-capable action for approval testing inside _brain/actions
    act_dir = tree / "_brain/actions"
    act_dir.mkdir(parents=True, exist_ok=True)
    (act_dir / "edit_notes.yaml").write_text(
        yaml.safe_dump({
            "id": "edit_notes",
            "name": "Edit Notes",
            "description": "Edit notes with approval.",
            "loop_mode": "single",
            "include_writes": True,
            "allowed_helpers": "all",
            "system_prompt": "Edit carefully.",
        })
    )

    reasoner_script = [
        # Turn 1 (ask action - reasoner stage): read & cite source
        '```final\nBackprop uses the chain rule [obsidian/scuola/ml/reti.md].\n```',
        # Turn 2 (edit_notes action): propose_edit -> wait approval -> confirm
        '```python run\nres = propose_edit("obsidian/scuola/ml/reti.md", "Updated via Web UI.", "clarify")\nprint(res)\n```',
        '```final\nApproved edit applied to [obsidian/scuola/ml/reti.md].\n```',
    ]
    retriever_script = [
        # Turn 1 retriever (ask two-phase)
        '- obsidian/scuola/ml/reti.md (locator: top) : "retropropagazione"',
    ]
    summarizer_script = [
        "SLUG: web-e2e-ml\n\n## Key points\n- Updated ML notes.\n\n## What was clarified\n- Chain rule confirmed via Web UI.\n"
    ]

    app, _, _ = _make_app(
        tree,
        tmp_path,
        reasoner_script=reasoner_script,
        retriever_script=retriever_script,
        summarizer_script=summarizer_script,
    )
    client = TestClient(app)

    # Static shell loads
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    topics = client.get("/api/topics").json()["topics"]
    assert "scuola/ml" in topics
    actions = [a["id"] for a in client.get("/api/actions").json()["actions"]]
    assert "ask" in actions and "edit_notes" in actions

    # 1. Start ask session on scuola/ml
    sess = client.post("/api/sessions", json={"topic": "scuola/ml", "action": "ask"}).json()["session"]
    sid = sess["id"]

    # 2. Chat + SSE stream + clickable source preview
    run1 = client.post(f"/api/sessions/{sid}/messages", json={"text": "How does backprop work?"}).json()["run_id"]
    sse1 = _parse_sse(client.get(f"/api/runs/{run1}/events").text)
    done1 = next(ev["result"] for ev in sse1 if ev["type"] == "done")
    assert "chain rule" in done1["text"]
    assert "obsidian/scuola/ml/reti.md" in done1["sources"]

    prev = client.get("/api/sources/preview", params={"path": "obsidian/scuola/ml/reti.md"}).json()
    assert prev["badge"] == "obsidian"
    assert "retropropagazione" in prev["content"]
    assert client.get("/api/sources/preview", params={"path": "../../etc/passwd"}).status_code == 403

    # 3. Switch to edit_notes session -> trigger propose_edit -> approve modal -> applied
    sess2 = client.post("/api/sessions", json={"topic": "scuola/ml", "action": "edit_notes"}).json()["session"]
    sid2 = sess2["id"]
    run2 = client.post(f"/api/sessions/{sid2}/messages", json={"text": "Update reti.md"}).json()["run_id"]

    # Wait briefly for approval_required to hit pending queue
    approval = None
    for _ in range(50):
        pend = client.get(f"/api/approvals/pending?session_id={sid2}").json()["pending"]
        if pend:
            approval = pend[0]
            break
        time.sleep(0.02)
    assert approval is not None and approval["action"] == "propose_edit"
    assert "---" in approval["payload"]["diff"]

    dec = client.post(f"/api/approvals/{approval['approval_id']}/decide", json={"approved": True}).json()
    assert dec["ok"] is True

    sse2 = _parse_sse(client.get(f"/api/runs/{run2}/events").text)
    done2 = next(ev["result"] for ev in sse2 if ev["type"] == "done")
    assert "Approved edit applied" in done2["text"]
    assert (tree / "obsidian/scuola/ml/reti.md").read_text() == "Updated via Web UI."

    # 4. End chat -> End Report shown (summary + approvals + tokens/cost)
    end_rep = client.post(f"/api/sessions/{sid2}/end").json()
    assert end_rep["summary_written"] is True
    assert end_rep["summary_path"].startswith("_brain/summaries/scuola/ml/")
    assert len(end_rep["write_report"]["approvals"]) == 1
    assert end_rep["write_report"]["approvals"][0]["status"] == "applied"
    assert end_rep["tokens_in"] > 0 and end_rep["total_cost_usd"] > 0

    # 5. Sessions list search & read-only reopening
    found = client.get("/api/sessions", params={"q": "Updated via Web UI"}).json()["sessions"]
    assert [s["id"] for s in found] == [sid2]
    det = client.get(f"/api/sessions/{sid2}").json()
    assert det["session"]["is_active"] is False
    assert len(det["executed_code"]) == 1
    assert client.post(f"/api/sessions/{sid2}/messages", json={"text": "after end"}).status_code == 400


def test_settings_persistence_validation_and_live_reload(tree, tmp_path):
    app, cfg_path, _ = _make_app(tree, tmp_path)
    client = TestClient(app)

    cur = client.get("/api/settings").json()
    assert cur["git"]["edit_with_unpushed_commits"] is True
    assert cur["git"]["edit_with_dirty_tree"] is False

    # Update folder rule + git flags + scheduler + sandbox limits
    folder_rules = dict(cur["folder_rules"])
    folder_rules["scuola/ml"] = {
        "index": {"enabled": True, "detail": "high"},
        "ocr": {"enabled": True},
    }
    resp = client.put(
        "/api/settings",
        json={
            "folder_rules": folder_rules,
            "git": {"edit_with_unpushed_commits": False, "edit_with_dirty_tree": True},
            "scheduler": {"enabled": False, "daily_time": "04:45"},
            "sandbox": {**cur["sandbox"], "wall_time_s": 45.0},
        },
    )
    assert resp.status_code == 200
    updated = resp.json()["settings"]

    # Overridden vs inherited visible
    ml_row = next(r for r in updated["folders"] if r["key"] == "scuola/ml")
    assert ml_row["detail"] == "high" and ml_row["detail_overridden"] is True
    assert updated["git"]["edit_with_unpushed_commits"] is False
    assert updated["git"]["edit_with_dirty_tree"] is True

    # Persisted to YAML on disk AND applied live to app.state.web.cfg
    reloaded = load_config(cfg_path)
    assert reloaded.scheduler.daily_time == "04:45"
    assert reloaded.sandbox.wall_time_s == 45.0
    assert reloaded.rule_for("scuola/ml").git_edit_with_dirty_tree is True
    assert app.state.web.cfg.sandbox.wall_time_s == 45.0

    # Invalid update rejected (422) without overwriting config
    bad = client.put("/api/settings", json={"scheduler": {"enabled": True, "daily_time": "99:99"}})
    assert bad.status_code == 422
    assert load_config(cfg_path).scheduler.daily_time == "04:45"


def test_indexing_dashboard_and_usage_views(tree, tmp_path):
    app, _, _ = _make_app(tree, tmp_path, reasoner_script=["Direct answer."])
    client = TestClient(app)

    sc = client.post("/api/indexing/scan", json={}).json()
    assert "stats" in sc
    idx_st = client.get("/api/indexing/status").json()
    assert idx_st["total_files"] > 0 and len(idx_st["runs"]) >= 1

    dry = client.post("/api/indexing/ocr/dry-run", json={}).json()
    assert "total_pages" in dry and "estimated_cost_usd" in dry

    # Generate one model call for usage stats
    sess = client.post("/api/sessions", json={"action": "ask"}).json()["session"]
    run = client.post(
        f"/api/sessions/{sess['id']}/messages",
        json={"text": "hi", "two_phase": False},
    ).json()["run_id"]
    _parse_sse(client.get(f"/api/runs/{run}/events").text)

    usage = client.get("/api/usage").json()
    assert usage["totals"]["calls"] >= 1
    assert any(r["role"] == "reasoner" for r in usage["per_role"])
    assert len(usage["per_day"]) >= 1
    assert any(s["session_id"] == sess["id"] for s in usage["per_session"])


def test_localhost_only_refuses_non_local_connections_and_auth_hook(tree, tmp_path):
    with pytest.raises(PermissionError):
        validate_bind_host("0.0.0.0")
    with pytest.raises(PermissionError):
        validate_bind_host("192.168.1.20")
    assert validate_bind_host("127.0.0.1") == "127.0.0.1"
    assert validate_bind_host("::1") == "::1"

    hook_calls = []

    def fake_auth(request):
        hook_calls.append(request.url.path)

    app, _, _ = _make_app(tree, tmp_path, auth_hook=fake_auth)
    client = TestClient(app)

    # Localhost works and runs auth_hook
    assert client.get("/health").status_code == 200
    assert "/health" in hook_calls

    # Non-local Host / X-Forwarded-For rejected with 403
    r1 = client.get("/health", headers={"Host": "192.168.1.50:8000"})
    assert r1.status_code == 403
    r2 = client.get("/health", headers={"X-Forwarded-For": "203.0.113.9"})
    assert r2.status_code == 403
