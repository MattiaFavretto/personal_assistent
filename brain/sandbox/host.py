"""Host side of the sandbox protocol: drives a child process running runner.py."""
from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import threading
import time
from typing import Callable

from brain.config.schema import SandboxSettings

from .base import Dispatch, SandboxResult
from .capture import BoundedCapture

MAX_RESULT_CHARS = 300_000


def kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def classify_exit(returncode: int | None) -> str:
    if returncode is None:
        return "Crashed"
    if returncode < 0:
        sig = -returncode
        if sig == getattr(signal, "SIGXCPU", -1):
            return "CpuLimit"
        if sig == getattr(signal, "SIGKILL", -1):
            return "Killed"  # often the kernel OOM killer
        return "Crashed"
    return "Crashed"


def drive(proc: subprocess.Popen, code: str, *, dispatch: Dispatch, manifest: list[dict],
          settings: SandboxSettings, allow_read=(), on_timeout: Callable[[], None] | None = None) -> SandboxResult:
    t0 = time.monotonic()
    out_cap = BoundedCapture(settings.stdout_cap_chars)
    err_cap = BoundedCapture(settings.stderr_cap_chars)
    lines: queue.Queue = queue.Queue()

    def read_ctrl() -> None:
        try:
            for raw in iter(proc.stdout.readline, b""):
                lines.put(raw)
        except (OSError, ValueError):
            pass
        lines.put(None)

    def read_err() -> None:
        try:
            while chunk := proc.stderr.read1(65536):
                err_cap.feed_bytes(chunk)
        except (OSError, ValueError):
            pass

    threads = [threading.Thread(target=read_ctrl, daemon=True), threading.Thread(target=read_err, daemon=True)]
    for t in threads:
        t.start()

    def send(obj: dict) -> None:
        proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
        proc.stdin.flush()

    done: dict | None = None
    error_type: str | None = None
    note = ""
    calls = 0
    deadline = t0 + settings.wall_time_s
    try:
        send({"t": "init", "code": code, "manifest": manifest, "allow_read": list(allow_read),
              "limits": {"cpu_s": settings.cpu_time_s, "memory_mb": settings.memory_mb}})
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                error_type, note = "Timeout", f"wall-clock limit of {settings.wall_time_s:g}s exceeded"
                break
            try:
                raw = lines.get(timeout=min(remaining, 0.25))
            except queue.Empty:
                continue
            if raw is None:  # EOF: child exited
                break
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            kind = msg.get("t")
            if kind == "out":
                out_cap.feed(msg["d"])
            elif kind == "err":
                err_cap.feed(msg["d"])
            elif kind == "done":
                done = msg
                break
            elif kind == "call":
                calls += 1
                if calls > settings.max_rpc_calls:
                    error_type, note = "RpcLimit", f"more than {settings.max_rpc_calls} helper calls"
                    break
                try:
                    result = dispatch(msg["fn"], msg.get("args", []), msg.get("kwargs", {}))
                    payload = json.dumps(result, default=str)
                    if len(payload) > MAX_RESULT_CHARS:
                        raise RuntimeError("helper result too large; use a narrower query")
                    reply = '{"t":"ret","id":%d,"ok":true,"result":%s}' % (msg["id"], payload)
                except Exception as e:  # reported to the sandboxed code as an exception
                    reply = json.dumps({"t": "ret", "id": msg["id"], "ok": False,
                                        "error_type": next(c.__name__ for c in type(e).__mro__ if c.__module__ == "builtins"),
                                        "error": str(e)[:1000]})
                proc.stdin.write(reply.encode("utf-8") + b"\n")
                proc.stdin.flush()
    except (BrokenPipeError, OSError):
        pass
    finally:
        if error_type == "Timeout" and on_timeout:
            on_timeout()
        kill_tree(proc)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        for t in threads:
            t.join(timeout=2)
        out_cap.feed_bytes(b"", final=True)

    violations: list[str] = []
    error = note or None
    if done is not None:
        violations = done.get("violations", [])
        if not done.get("ok"):
            error_type, error = done.get("error_type") or "Error", done.get("error")
    elif error_type is None:
        error_type = classify_exit(proc.returncode)
        error = f"sandbox process ended unexpectedly (exit {proc.returncode})"
    if note:
        err_cap.feed(f"\n[sandbox] {note}\n")
    return SandboxResult(
        ok=error_type is None, stdout=out_cap.text(), stderr=err_cap.text(),
        truncated=out_cap.truncated or err_cap.truncated,
        duration_ms=int((time.monotonic() - t0) * 1000), error_type=error_type,
        error=error, violations=violations)
