import time

import pytest

from brain.config.schema import SandboxSettings
from brain.helpers import HelperContext
from brain.index import Scanner
from brain.sandbox import BoundedCapture, DockerSandbox, SubprocessSandbox, run_snippet


@pytest.fixture
def ctx(cfg, conn):
    Scanner(cfg, conn).scan()
    return HelperContext(cfg, conn)


def sbx(**kw):
    base = dict(wall_time_s=8, cpu_time_s=2, memory_mb=256)
    return SubprocessSandbox(SandboxSettings(**{**base, **kw}))


def run(ctx, code, **kw):
    return run_snippet(ctx, code, sbx(**kw))


def test_search_snippet_runs_and_is_bounded(ctx):
    r = run(ctx, 'print(search("gradient descent", topic="scuola"))')
    assert r.ok and "readme.txt" in r.stdout and r.error_type is None and r.duration_ms < 5000
    r = run(ctx, 'from brain_api import *\nprint(len(read_file("drive/scuola/ml/readme.txt")))')
    assert r.ok and r.stdout.strip() == "22"
    r = run(ctx, 'print(grep(r"\\w+", max_results=100))', stdout_cap_chars=300)
    assert r.ok and len(r.stdout) < 400 and r.truncated and "[... truncated" in r.stdout


def test_helper_errors_surface_as_exceptions(ctx):
    r = run(ctx, 'try:\n    read_file("/etc/passwd")\nexcept PermissionError as e:\n    print("denied:", e)')
    assert r.ok and "denied:" in r.stdout
    r = run(ctx, 'read_file("../../etc/passwd")')
    assert not r.ok and r.error_type == "PermissionError" and "PermissionError" in r.stderr
    r = run(ctx, 'create_file("a.md", "x")')
    assert r.error_type == "PermissionError"
    r = run(ctx, "search()")
    assert r.error_type == "TypeError"


def test_write_to_drive_is_blocked_and_reported(ctx, tree):
    target = tree / "drive/lavoro/acme/evil.txt"
    for code in [
        f'open({str(target)!r}, "w").write("x")',
        f'import os; os.open({str(target)!r}, os.O_CREAT | os.O_WRONLY)',
        f'import os; os.remove({str(tree / "drive/scuola/ml/readme.txt")!r})',
        f'import pathlib; pathlib.Path({str(target)!r}).write_text("x")',
        f'import shutil; shutil.copy({str(tree / "drive/scuola/ml/readme.txt")!r}, {str(target)!r})',
        f'import os; os.mkdir({str(tree / "drive/newdir")!r})',
        'open("rel.txt", "w")',
    ]:
        r = run(ctx, code)
        assert not r.ok and r.error_type == "SandboxViolation", code
        assert r.violations and "[sandbox] blocked" in r.stderr
    assert not target.exists() and (tree / "drive/scuola/ml/readme.txt").exists()
    assert not (tree / "drive/newdir").exists()


def test_swallowed_violation_is_still_reported(ctx):
    r = run(ctx, 'try:\n    open("/etc/passwd")\nexcept Exception:\n    pass\nprint("carry on")')
    assert r.ok and "carry on" in r.stdout
    assert r.violations and "/etc/passwd" in r.violations[0]


def test_network_and_processes_blocked(ctx):
    for code in [
        "import socket; socket.socket()",
        "import socket; socket.create_connection(('127.0.0.1', 9))",
        "import urllib.request; urllib.request.urlopen('http://example.com')",
        "import subprocess; subprocess.run(['ls'])",
        "import os; os.system('ls')",
        "import os; os.fork()",
        "import ctypes; ctypes.CDLL(None)",
    ]:
        r = run(ctx, code)
        assert not r.ok and r.violations, code
        if "urllib" not in code:  # urllib wraps the error into URLError, still reported as a violation
            assert r.error_type == "SandboxViolation", code


def test_reads_outside_roots_blocked_inside_allowed(ctx, tree):
    for code in ['open("/etc/passwd").read()', 'import os; os.listdir("/")',
                 f'open({str(tree.parent / "secret")!r})', 'open("/proc/self/environ")']:
        r = run(ctx, code)
        assert not r.ok and r.error_type == "SandboxViolation", code
    r = run(ctx, f'print(open({str(tree / "drive/scuola/ml/readme.txt")!r}).read())')
    assert r.ok and "gradient" in r.stdout  # read-only access to the mirror itself
    r = run(ctx, "import json, re, math, datetime, collections, itertools; print(math.sqrt(16))")
    assert r.ok and r.stdout.strip() == "4.0"


def test_git_dir_not_readable(ctx, tree):
    (tree / "drive/lavoro/.git").mkdir()
    (tree / "drive/lavoro/.git/config").write_text("url=secret")
    r = run(ctx, f'open({str(tree / "drive/lavoro/.git/config")!r}).read()')
    assert r.error_type == "SandboxViolation"


def test_environment_is_clean(ctx, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_supersecret")
    r = run(ctx, "import os; print(sorted(os.environ))")
    assert r.ok and "GITHUB_TOKEN" not in r.stdout and "ghp_" not in r.stdout


def test_infinite_loop_killed_by_cpu_limit(ctx):
    t = time.monotonic()
    r = run(ctx, "while True: pass", cpu_time_s=1, wall_time_s=10)
    assert not r.ok and r.error_type in ("CpuLimit", "Killed") and time.monotonic() - t < 5


def test_wall_clock_limit(ctx):
    t = time.monotonic()
    r = run(ctx, "import time; print('start', flush=True); time.sleep(30)", wall_time_s=1, cpu_time_s=20)
    assert not r.ok and r.error_type == "Timeout" and time.monotonic() - t < 5
    assert "start" in r.stdout and "wall-clock" in r.stderr


def test_memory_bomb(ctx):
    for code in ["x = bytearray(10**10)", "l = []\nwhile True: l.append(bytearray(10**7))",
                 "s = 'a'\nwhile True: s += s"]:
        t = time.monotonic()
        r = run(ctx, code, memory_mb=256, wall_time_s=10)
        assert not r.ok and r.error_type in ("MemoryError", "Killed", "Crashed", "CpuLimit"), (code, r)
        assert time.monotonic() - t < 8


def test_output_cap_middle_truncation(ctx):
    r = run(ctx, 'print("A" * 50000 + "MIDDLE" + "Z" * 50000)', stdout_cap_chars=1000)
    assert r.ok and r.truncated and len(r.stdout) < 1100
    assert r.stdout.startswith("AAA") and r.stdout.rstrip().endswith("ZZZ")
    assert "MIDDLE" not in r.stdout and "[... truncated 99" in r.stdout
    r = run(ctx, 'import sys\nfor i in range(200): print("e" * 100, file=sys.stderr)', stderr_cap_chars=500)
    assert r.truncated and len(r.stderr) < 650


def test_errors(ctx):
    assert run(ctx, "def (:").error_type == "SyntaxError"
    r = run(ctx, "1/0")
    assert r.error_type == "ZeroDivisionError" and 'File "<snippet>", line 1' in r.stderr
    assert run(ctx, "import sys; sys.exit(3)").error_type == "SystemExit"
    assert run(ctx, "import sys; sys.exit(0)").ok
    assert run(ctx, "x" * 10, ).error_type == "NameError"
    r = run(ctx, "x = 1", max_code_chars=0 + 1)
    assert r.error_type == "CodeTooLong"


def test_rpc_call_limit(ctx):
    r = run(ctx, "for i in range(50): file_info('drive')", max_rpc_calls=5)
    assert not r.ok and r.error_type == "RpcLimit"


def test_result_dict_shape(ctx):
    d = run(ctx, "print(1)").to_dict()
    assert {"ok", "stdout", "stderr", "truncated", "duration_ms", "error_type"} <= set(d)


def test_bounded_capture():
    c = BoundedCapture(100)
    for _ in range(1000):
        c.feed("x" * 10)
    t = c.text()
    assert c.truncated and len(t) < 150 and "[... truncated 9900 chars ...]" in t
    c = BoundedCapture(100)
    c.feed("short")
    assert c.text() == "short" and not c.truncated
    c = BoundedCapture(10)
    c.feed_bytes("è".encode()[:1]); c.feed_bytes("è".encode()[1:])  # split multibyte char
    assert c.text() == "è"


def test_docker_command_hardening():
    cmd = DockerSandbox(SandboxSettings(memory_mb=300)).command("n")
    joined = " ".join(cmd)
    for flag in ["--network none", "--read-only", "--cap-drop ALL", "no-new-privileges", "--memory 300m",
                 "--pids-limit 64"]:
        assert flag in joined
    assert joined.count("-v ") == 1 and ":ro" in joined  # only runner.py, read-only


def test_docker_unavailable_reported(ctx):
    r = DockerSandbox(docker_bin="definitely-not-docker").run(
        "print(1)", dispatch=lambda *a: None, manifest=[])
    assert not r.ok and r.error_type == "DockerUnavailable"


@pytest.mark.skipif(not DockerSandbox.available(), reason="docker not available")
def test_docker_integration(ctx):
    sb = DockerSandbox(SandboxSettings(wall_time_s=60, docker_image="python:3.12-slim"))
    r = run_snippet(ctx, 'print(search("gradient")[0]["path"])', sb)
    if r.error_type == "Crashed" and "Unable to find image" in r.stderr:
        pytest.skip("docker image not pulled")
    assert r.ok and "readme.txt" in r.stdout
    r = run_snippet(ctx, "import socket; socket.create_connection(('1.1.1.1', 80), 2)", sb)
    assert not r.ok
