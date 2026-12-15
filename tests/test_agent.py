import time
import pytest

from brain.agent import AgentLoop, AgentTask, ContextManager, Conversation, parse_reply, truncate_middle
from brain.config import BrainConfig
from brain.config.schema import ProfileConfig
from brain.helpers import HelperContext
from brain.index import Scanner
from brain.models import FakeAdapter, Message, ModelRouter
from brain.models.types import Completion, Usage


@pytest.fixture
def agent_env(cfg, conn, tree):
    Scanner(cfg, conn).scan()
    hctx = HelperContext(cfg, conn)
    router = ModelRouter(cfg, conn)
    return cfg, conn, hctx, router


def test_parse_reply():
    r = parse_reply("Some text before\n```python run\nprint(1)\n```\nsome text after")
    assert r.kind == "code" and r.code == "print(1)" and r.extra_blocks == 0

    r2 = parse_reply("```python run\nprint(1)\n```\n```python run\nprint(2)\n```")
    assert r2.kind == "code" and r2.code == "print(1)" and r2.extra_blocks == 1

    r3 = parse_reply("```final\nThis is the answer.\n```")
    assert r3.kind == "final" and r3.final == "This is the answer."

    r4 = parse_reply("Plain text answer without code blocks.")
    assert r4.kind == "final" and r4.final == "Plain text answer without code blocks."

    r5 = parse_reply("```python run\nprint('unclosed')\n")
    assert r5.kind == "malformed"


def test_scripted_three_iterations_final_answer(agent_env):
    cfg, conn, hctx, router = agent_env

    # 3 iterations:
    # 1. code: search
    # 2. code: read_file
    # 3. final answer
    script = [
        '```python run\nprint(search("gradient", topic="scuola"))\n```',
        '```python run\nprint(read_file("drive/scuola/ml/readme.txt"))\n```',
        '```final\nGradient descent is described in readme.txt.\n```',
    ]
    fake = FakeAdapter(script)
    router.register_adapter("reasoner_fake", fake)
    cfg.models.profiles["reasoner_fake"] = ProfileConfig(adapter="fake")
    cfg.models.roles["reasoner"] = "reasoner_fake"

    loop = AgentLoop(router, hctx)
    conv = Conversation()
    res = loop.ask(conv, "Where is gradient descent documented?", AgentTask(topic="scuola/ml"))

    assert res.stop_reason == "final"
    assert res.iterations == 3
    assert "readme.txt" in res.text
    assert len(res.steps) == 3
    assert res.steps[0].kind == "code"
    assert res.steps[1].kind == "code"
    assert res.steps[2].kind == "final"
    assert res.total_tokens > 0

    # Verify conversation state
    assert len(conv.turns) == 6  # user, asst(code), tool, asst(code), tool, asst(final)
    assert conv.turns[0].role == "user"
    assert conv.turns[-1].content.endswith("Gradient descent is described in readme.txt.\n```")


def test_iteration_limit_enforced(agent_env):
    cfg, conn, hctx, router = agent_env
    cfg.agent.max_iterations = 2

    # Model wants to run code forever; on force_final, provides final answer
    script = [
        '```python run\nprint("step 1")\n```',
        '```python run\nprint("step 2")\n```',
        'Final answer given after forced limit.',
    ]
    fake = FakeAdapter(script)
    router.register_adapter("loop_fake", fake)
    task = AgentTask(profile="loop_fake")

    # register profile in config
    cfg.models.profiles["loop_fake"] = ProfileConfig(adapter="fake")

    loop = AgentLoop(router, hctx)
    conv = Conversation()
    res = loop.ask(conv, "Do something", task)

    assert res.stop_reason == "max_iterations"
    assert res.iterations == 3  # 2 normal iterations + 1 forced final
    assert "Final answer" in res.text


def test_token_limit_enforced(agent_env):
    cfg, conn, hctx, router = agent_env
    cfg.agent.max_total_tokens = 50

    # First call will consume ~60 tokens
    c1 = Completion(
        '```python run\nprint("token heavy")\n```',
        Usage(input_tokens=40, output_tokens=20)
    )
    c2 = Completion("Final answer within token limit force.", Usage(input_tokens=20, output_tokens=10))

    fake = FakeAdapter([c1, c2])
    router.register_adapter("tok_fake", fake)
    cfg.models.profiles["tok_fake"] = ProfileConfig(adapter="fake")
    task = AgentTask(profile="tok_fake")

    loop = AgentLoop(router, hctx)
    conv = Conversation()
    res = loop.ask(conv, "Calculate", task)

    assert res.stop_reason == "max_tokens"
    assert "Final answer" in res.text


def test_time_limit_enforced(agent_env):
    cfg, conn, hctx, router = agent_env
    cfg.agent.max_wall_s = 5.0

    current_time = [100.0]

    def mock_clock():
        return current_time[0]

    def on_step1(msgs):
        # Time jumps past the limit
        current_time[0] += 10.0
        return '```python run\nprint("running slow")\n```'

    script = [
        on_step1,
        "Best effort answer after timeout.",
    ]
    fake = FakeAdapter(script)
    router.register_adapter("time_fake", fake)
    cfg.models.profiles["time_fake"] = ProfileConfig(adapter="fake")
    task = AgentTask(profile="time_fake")

    loop = AgentLoop(router, hctx, clock=mock_clock)
    conv = Conversation()
    res = loop.ask(conv, "Take your time", task)

    assert res.stop_reason == "max_time"
    assert "Best effort answer" in res.text


def test_consecutive_errors_limit_and_recovery(agent_env):
    cfg, conn, hctx, router = agent_env
    cfg.agent.max_consecutive_errors = 2

    # 1. Error: divide by zero
    # 2. Error: repeating same code
    # 3. Forced final answer
    script = [
        '```python run\nprint(1/0)\n```',
        '```python run\nprint(1/0)\n```',  # duplicate code triggers error
        'Recovered final answer.',
    ]
    fake = FakeAdapter(script)
    router.register_adapter("err_fake", fake)
    cfg.models.profiles["err_fake"] = ProfileConfig(adapter="fake")

    loop = AgentLoop(router, hctx)
    conv = Conversation()
    res = loop.ask(conv, "Do math", AgentTask(profile="err_fake"))

    assert res.stop_reason == "errors"
    assert "Recovered final answer" in res.text

    # Now test recovery: model fixes error on step 2
    recovery_script = [
        '```python run\nprint(1/0)\n```',
        '```python run\nprint(42)\n```',
        'Answer is 42.',
    ]
    fake_rec = FakeAdapter(recovery_script)
    router.register_adapter("err_rec", fake_rec)
    cfg.models.profiles["err_rec"] = ProfileConfig(adapter="fake")

    conv2 = Conversation()
    res2 = loop.ask(conv2, "Do math again", AgentTask(profile="err_rec"))
    assert res2.stop_reason == "final"
    assert "42" in res2.text


def test_two_phase_mode(agent_env):
    cfg, conn, hctx, router = agent_env

    # Phase 1 (retriever): gathers evidence, returns evidence pack
    # Phase 2 (reasoner): answers from evidence pack
    retriever_script = [
        '```python run\nprint(search("gradient", topic="scuola"))\n```',
        '- drive/scuola/ml/readme.txt: "gradient descent notes"',
    ]
    reasoner_script = [
        "Based on drive/scuola/ml/readme.txt, gradient descent notes are stored there.",
    ]

    r_fake = FakeAdapter(retriever_script)
    re_fake = FakeAdapter(reasoner_script)
    router.register_adapter("prof_retriever", r_fake)
    router.register_adapter("prof_reasoner", re_fake)

    cfg.models.profiles["prof_retriever"] = ProfileConfig(adapter="fake")
    cfg.models.profiles["prof_reasoner"] = ProfileConfig(adapter="fake")
    cfg.models.roles["retriever"] = "prof_retriever"
    cfg.models.roles["reasoner"] = "prof_reasoner"

    loop = AgentLoop(router, hctx)
    conv = Conversation()
    res = loop.ask(conv, "What is in ml notes?", AgentTask(two_phase=True, topic="scuola/ml"))

    assert res.stop_reason == "final"
    assert res.evidence is not None
    assert "gradient descent notes" in res.evidence
    assert "Based on drive/scuola/ml/readme.txt" in res.text
    assert len(r_fake.calls) == 2
    assert len(re_fake.calls) == 1


def test_context_truncation_and_compression(agent_env):
    cfg, conn, hctx, router = agent_env
    s = cfg.agent
    s.compress_threshold_tokens = 50   # low threshold to trigger compression easily
    s.keep_recent_turns = 2            # keep last 2 exchanges verbatim
    s.keep_recent_tool_outputs = 1
    s.tool_output_recent_chars = 100
    s.tool_output_old_chars = 40
    s.summary_max_chars = 200

    conv = Conversation()
    # Add multiple exchanges with big tool outputs
    for i in range(5):
        conv.add_user(f"Question {i}")
        conv.add_assistant(f"Code {i}")
        conv.add_tool("X" * 300)  # tool output that will get truncated
        conv.add_assistant(f"Answer {i}")

    # Check truncation in rendered messages
    cm = ContextManager(s)
    rendered = cm.render(conv, [Message("system", "SYS")])

    # Oldest tool outputs should be truncated to ~40 chars
    # Most recent tool output should be truncated to ~100 chars
    tool_msgs = [m.content for m in rendered if "[... truncated" in m.content]
    assert len(tool_msgs) >= 4

    # Trigger compression
    compressed = cm.compress_if_needed(conv, [Message("system", "SYS")])
    assert compressed is True
    assert conv.summary != ""
    assert len(conv.archived) > 0

    # Ensure last turns (exchanges 3 and 4) are kept verbatim
    exchanges = {t.exchange for t in conv.turns}
    assert 3 in exchanges and 4 in exchanges
    assert 0 not in exchanges and 1 not in exchanges
    assert conv.turns[-1].content == "Answer 4"


def test_cli_ask(tmp_path, capsys):
    from brain.cli import main
    import yaml

    root = tmp_path / "D"
    (root / "drive/scuola/ml").mkdir(parents=True)
    (root / "drive/scuola/ml/note.txt").write_text("deep learning")
    cfg_file = tmp_path / "brain.config.yaml"
    cfg_data = {
        "drive_root": str(root),
        "db_path": str(tmp_path / "brain.db"),
        "models": {
            "profiles": {
                "mock": {"adapter": "fake", "script": ["The answer is 42."]}
            },
            "roles": {
                "reasoner": "mock"
            }
        }
    }
    cfg_file.write_text(yaml.safe_dump(cfg_data))

    rc = main(["-c", str(cfg_file), "ask", "What is the answer?", "--topic", "scuola/ml"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "The answer is 42." in captured.out

