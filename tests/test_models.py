import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from brain.config import BrainConfig
from brain.config.schema import ProfileConfig
from brain.index import connect
from brain.models import (AdapterError, AnthropicAdapter, AntigravityCLIAdapter, FakeAdapter, Image, Message,
                          ModelCapabilityError, ModelRouter, OpenAIAdapter, OpenAICompatAdapter)
from brain.models.cli_adapter import serialize_messages, strip_decoration

FAKE_CLI = str(Path(__file__).with_name("fake_cli.py"))
MSGS = [Message("system", "SYS", cache=True), Message("user", "hi"), Message("assistant", "yo"),
        Message("user", "q2")]


# ------------------------------------------------------------------ local fake HTTP API
class _Handler(BaseHTTPRequestHandler):
    log: list = []
    mode = "json"

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).log.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
        if type(self).mode == "error":
            self.send_response(401); self.end_headers(); self.wfile.write(b'{"error":"bad key sk-secret"}'); return
        anth = self.path.endswith("/messages")
        if body.get("stream"):
            if type(self).mode == "nostream":
                self.send_response(400); self.end_headers(); self.wfile.write(b"streaming unsupported"); return
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            if anth:
                evs = [{"type": "message_start", "message": {"usage": {"input_tokens": 6, "cache_read_input_tokens": 4}}},
                       {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hel"}},
                       {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "lo"}},
                       {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}}]
            else:
                evs = [{"choices": [{"delta": {"content": "Hel"}}]}, {"choices": [{"delta": {"content": "lo"}}]},
                       {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                       {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 3,
                                                 "prompt_tokens_details": {"cached_tokens": 4}}}]
            for e in evs:
                self.wfile.write(f"data: {json.dumps(e)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        if anth:
            out = {"content": [{"type": "text", "text": "Hello"}], "stop_reason": "end_turn",
                   "usage": {"input_tokens": 6, "cache_read_input_tokens": 4, "output_tokens": 3}}
        else:
            out = {"choices": [{"message": {"content": "Hello"}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 10, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}}}
        data = json.dumps(out).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)


@pytest.fixture
def server():
    _Handler.log, _Handler.mode = [], "json"
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", _Handler
    srv.shutdown()


def test_anthropic_payload_cache_and_usage(server, monkeypatch):
    url, h = server
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    a = AnthropicAdapter(base_url=url)
    img = Image("image/png", b"\x89PNG")
    c = a.complete(MSGS, model="m", max_tokens=50, temperature=0.2, images=[img])
    req = h.log[0]
    assert req["path"] == "/v1/messages" and req["headers"]["x-api-key"] == "sk-ant-test"
    b = req["body"]
    assert b["system"] == [{"type": "text", "text": "SYS", "cache_control": {"type": "ephemeral"}}]
    assert [m["role"] for m in b["messages"]] == ["user", "assistant", "user"]
    assert b["messages"][-1]["content"][0]["type"] == "image" and b["messages"][-1]["content"][1]["text"] == "q2"
    assert b["max_tokens"] == 50 and b["temperature"] == 0.2
    assert c.text == "Hello" and (c.usage.input_tokens, c.usage.output_tokens, c.usage.cached_tokens) == (10, 3, 4)


def test_anthropic_merges_same_role_and_requires_key(server, monkeypatch):
    url, h = server
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("brain.credentials.get_secret", lambda n: None)
    with pytest.raises(AdapterError, match="missing API key"):
        AnthropicAdapter(base_url=url).complete(MSGS, model="m", max_tokens=5)
    a = AnthropicAdapter(base_url=url, api_key="k")
    a.complete([Message("user", "a"), Message("user", "b")], model="m", max_tokens=5)
    assert h.log[-1]["body"]["messages"] == [{"role": "user", "content": "a\n\nb"}]


@pytest.mark.parametrize("cls,path", [(AnthropicAdapter, "/v1/messages"), (OpenAIAdapter, "/chat/completions")])
def test_streaming_and_fallback(server, cls, path):
    url, h = server
    a = cls(base_url=url, api_key="k", stream=True)
    seen = []
    c = a.complete(MSGS, model="m", max_tokens=5, on_text=seen.append)
    assert c.text == "Hello" and seen == ["Hel", "lo"] and h.log[-1]["body"]["stream"] is True
    assert (c.usage.input_tokens, c.usage.output_tokens, c.usage.cached_tokens) == (10, 3, 4)
    h.mode = "nostream"  # server rejects streaming -> non-streaming fallback
    seen.clear()
    c = a.complete(MSGS, model="m", max_tokens=5, on_text=seen.append)
    assert c.text == "Hello" and seen == ["Hello"] and "stream" not in h.log[-1]["body"]


def test_openai_and_compat(server, monkeypatch):
    url, h = server
    a = OpenAIAdapter(base_url=url, api_key="sk-x")
    c = a.complete(MSGS, model="gpt", max_tokens=7, images=[Image("image/png", b"x")])
    b = h.log[-1]["body"]
    assert h.log[-1]["headers"]["authorization"] == "Bearer sk-x"
    assert b["max_completion_tokens"] == 7 and b["messages"][0] == {"role": "system", "content": "SYS"}
    assert b["messages"][-1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert c.usage.cached_tokens == 4
    comp = OpenAICompatAdapter(base_url=url)  # no key needed, max_tokens field, no vision by default
    comp.complete(MSGS, model="llama", max_tokens=9)
    assert "authorization" not in h.log[-1]["headers"] and h.log[-1]["body"]["max_tokens"] == 9
    assert "vision" not in comp.capabilities and "vision" in OpenAICompatAdapter(base_url=url, vision=True).capabilities
    with pytest.raises(AdapterError):
        OpenAICompatAdapter()


def test_http_error_never_leaks_key(server):
    url, h = server
    h.mode = "error"
    with pytest.raises(AdapterError) as e:
        AnthropicAdapter(base_url=url, api_key="sk-secret").complete(MSGS, model="m", max_tokens=5)
    assert "401" in str(e.value) and "sk-secret" not in str(e.value)
    with pytest.raises(AdapterError, match="cannot reach"):
        OpenAICompatAdapter(base_url="http://127.0.0.1:9", timeout_s=2).complete(MSGS, model="m", max_tokens=5)


# ------------------------------------------------------------------ CLI adapter contract
def cli(**kw):
    return AntigravityCLIAdapter(command=[sys.executable, FAKE_CLI], timeout_s=kw.pop("timeout_s", 20), **kw)


def test_cli_contract_json(monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_CLI_LOG", str(tmp_path / "log.json"))
    c = cli().complete(MSGS, model="Gemini 3.8 Flash (Medium)", max_tokens=100)
    assert c.text == "hello from cli"
    assert (c.usage.input_tokens, c.usage.output_tokens, c.usage.cached_tokens) == (100, 7, 60)
    assert not c.usage.estimated
    seen = json.loads((tmp_path / "log.json").read_text())
    assert seen["argv"] == ["--output-format", "json", "--model", "Gemini 3.8 Flash (Medium)"]
    assert seen["cwd_files"] == []                     # ran in an empty temp dir
    p = seen["stdin"]                                  # whole history serialized with role delimiters
    assert p.index("<<<SYSTEM>>>\nSYS") < p.index("<<<USER>>>\nhi") < p.index("<<<ASSISTANT>>>\nyo") < p.index("<<<USER>>>\nq2")
    assert "Do NOT use any tools" in p


def test_cli_default_model_omits_flag_and_arg_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_CLI_LOG", str(tmp_path / "log.json"))
    cli().complete(MSGS, model="default", max_tokens=1)
    assert json.loads((tmp_path / "log.json").read_text())["argv"] == ["--output-format", "json"]
    cli(prompt_via="arg").complete([Message("user", "q")], model="default", max_tokens=1)
    seen = json.loads((tmp_path / "log.json").read_text())
    assert seen["argv"][-2] == "-p" and "<<<USER>>>\nq" in seen["argv"][-1] and seen["stdin"] == ""


def test_cli_text_mode_strips_decoration_and_estimates(monkeypatch):
    monkeypatch.setenv("FAKE_CLI_MODE", "text")
    c = cli(output_format="text").complete(MSGS, model="default", max_tokens=1)
    assert c.text == "final answer line 1\nline 2" and c.usage.estimated and c.usage.input_tokens > 0


def test_cli_failures(monkeypatch):
    monkeypatch.setenv("FAKE_CLI_MODE", "fail")
    with pytest.raises(AdapterError, match=r"code 3.*not logged in") as e:
        cli().complete(MSGS, model="default", max_tokens=1)
    assert "\x1b" not in str(e.value)
    monkeypatch.setenv("FAKE_CLI_MODE", "hang")
    with pytest.raises(AdapterError, match="timed out"):
        cli(timeout_s=1).complete(MSGS, model="default", max_tokens=1)
    monkeypatch.setenv("FAKE_CLI_MODE", "empty")
    with pytest.raises(AdapterError, match="empty"):
        cli().complete(MSGS, model="default", max_tokens=1)
    monkeypatch.setenv("FAKE_CLI_MODE", "json_fail_status")
    with pytest.raises(AdapterError, match="status"):
        cli().complete(MSGS, model="default", max_tokens=1)
    monkeypatch.setenv("FAKE_CLI_MODE", "badjson")
    assert cli().complete(MSGS, model="default", max_tokens=1).text == "{not json at all"  # degrade to text
    with pytest.raises(AdapterError, match="not found"):
        AntigravityCLIAdapter(command="definitely-not-a-cli").complete(MSGS, model="default", max_tokens=1)
    with pytest.raises(AdapterError, match="images"):
        cli().complete(MSGS, model="default", max_tokens=1, images=[Image("image/png", b"x")])


def test_strip_decoration_and_serialize():
    assert strip_decoration("\x1b[1mhi\x1b[0m\r\n⠙ Thinking...\n\nbye\n") == "hi\n\nbye"
    assert serialize_messages([Message("user", "x")]).rstrip().endswith("reply with the answer only)")


# ------------------------------------------------------------------ router
def make_cfg(tmp_path, roles, profiles=None):
    profiles = profiles or {
        "a": {"adapter": "fake", "script": ["from A", "from A 2"], "price": {"input": 1.0, "output": 2.0}},
        "b": {"adapter": "antigravity_cli", "command": [sys.executable, FAKE_CLI]},
        "novision": {"adapter": "openai_compat", "base_url": "http://127.0.0.1:9", "model": "m"},
        "vision": {"adapter": "fake"},
    }
    return BrainConfig(drive_root=tmp_path, db_path=tmp_path / "x.db",
                       models={"profiles": profiles, "roles": roles})


def test_swapping_role_profile_changes_adapter_without_code_changes(tmp_path):
    r1 = ModelRouter(make_cfg(tmp_path, {"reasoner": "a"}))
    r2 = ModelRouter(make_cfg(tmp_path, {"reasoner": "b"}))
    assert type(r1.resolve("reasoner").adapter) is FakeAdapter
    assert type(r2.resolve("reasoner").adapter) is AntigravityCLIAdapter
    assert r1.complete("reasoner", MSGS).text == "from A"
    assert r2.complete("reasoner", MSGS).text == "hello from cli"


def test_override_precedence_and_errors(tmp_path):
    r = ModelRouter(make_cfg(tmp_path, {"reasoner": "a", "indexer": "a"}))
    assert r.resolve("reasoner").profile_name == "a"
    assert r.resolve("reasoner", role_overrides={"reasoner": "b"}).profile_name == "b"           # action
    assert r.resolve("reasoner", role_overrides={"reasoner": "b"}, profile="vision").profile_name == "vision"  # chat
    with pytest.raises(ValueError, match="no profile"):
        r.resolve("summarizer")
    with pytest.raises(ValueError, match="unknown model profile"):
        r.resolve("reasoner", profile="zzz")
    with pytest.raises(Exception, match="unknown profile"):
        make_cfg(tmp_path, {"reasoner": "missing"})


def test_vision_capability_checked(tmp_path):
    r = ModelRouter(make_cfg(tmp_path, {"ocr": "novision", "reasoner": "novision", "indexer": "vision"}))
    with pytest.raises(ModelCapabilityError, match="role 'ocr' needs a vision-capable model.*'novision'"):
        r.resolve("ocr")
    with pytest.raises(ModelCapabilityError):
        r.complete("reasoner", MSGS, images=[Image("image/png", b"x")])
    assert r.resolve("indexer", needs_vision=True)  # vision-capable profile passes
    r2 = ModelRouter(make_cfg(tmp_path, {"ocr": "b"}))
    with pytest.raises(ModelCapabilityError):                          # the CLI cannot see images
        r2.resolve("ocr")
    ok = make_cfg(tmp_path, {"ocr": "nv"}, {"nv": {"adapter": "openai_compat", "base_url": "http://x/v1", "vision": True}})
    assert ModelRouter(ok).resolve("ocr")                             # explicit vision: true is honoured


def test_call_logging_and_cost(tmp_path, caplog):
    cfg = make_cfg(tmp_path, {"reasoner": "a"})
    conn = connect(cfg.db_path)
    r = ModelRouter(cfg, conn)
    with caplog.at_level("INFO", logger="brain.models"):
        r.complete("reasoner", MSGS, session_id=7)
    row = conn.execute("SELECT * FROM model_calls").fetchone()
    assert (row["role"], row["profile"], row["adapter"], row["ok"], row["session_id"]) == ("reasoner", "a", "fake", 1, 7)
    assert row["input_tokens"] > 0 and row["context_tokens_est"] > 0 and row["duration_ms"] >= 0
    assert row["cost_usd"] == pytest.approx((row["input_tokens"] * 1 + row["output_tokens"] * 2) / 1e6)
    assert "context~" in caplog.text and "role=reasoner" in caplog.text
    r.adapter_for("a").script = [AdapterError("down")]
    with pytest.raises(AdapterError):
        r.complete("reasoner", MSGS)
    bad = conn.execute("SELECT * FROM model_calls ORDER BY id DESC").fetchone()
    assert bad["ok"] == 0 and "down" in bad["error"]


def test_profile_schema_validation():
    with pytest.raises(Exception):
        ProfileConfig(adapter="nope")
    with pytest.raises(Exception):
        ProfileConfig(adapter="fake", api_key="sk-leak")  # keys are never configured inline
