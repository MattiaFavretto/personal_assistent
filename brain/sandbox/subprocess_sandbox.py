"""SubprocessSandbox: restricted child Python process (works on Linux/macOS/Windows)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from brain.config.schema import SandboxSettings

from .base import Dispatch, SandboxResult
from .host import drive

RUNNER = Path(__file__).with_name("runner.py")


class SubprocessSandbox:
    """Runs code in ``python -I -S runner.py`` with an empty environment, an empty
    temp cwd, RLIMIT_CPU/AS/FSIZE (POSIX), an in-process audit hook blocking
    network/exec/writes/out-of-root reads, and a host-enforced wall-clock limit.
    Helpers execute in the host over a JSON channel on stdin/stdout."""

    def __init__(self, settings: SandboxSettings | None = None):
        self.settings = settings or SandboxSettings()

    def command(self) -> list[str]:
        return [sys.executable, "-I", "-S", "-B", str(RUNNER)]

    def run(self, code: str, *, dispatch: Dispatch, manifest: list[dict],
            allow_read: Sequence[str] = ()) -> SandboxResult:
        if len(code) > self.settings.max_code_chars:
            return SandboxResult(ok=False, error_type="CodeTooLong",
                                 error=f"code exceeds {self.settings.max_code_chars} chars")
        env = {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"}
        if sys.platform == "win32":
            import os
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
        with tempfile.TemporaryDirectory(prefix="brain-sbx-") as cwd:
            proc = subprocess.Popen(
                self.command(), cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, close_fds=True,
                start_new_session=(sys.platform != "win32"))
            return drive(proc, code, dispatch=dispatch, manifest=manifest, settings=self.settings,
                         allow_read=allow_read)
