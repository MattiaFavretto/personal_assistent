"""DockerSandbox: same protocol, stronger isolation (optional, needs Docker)."""
from __future__ import annotations

import shutil
import subprocess
import uuid
from typing import Sequence

from brain.config.schema import SandboxSettings

from .base import Dispatch, SandboxResult
from .host import drive
from .subprocess_sandbox import RUNNER


class DockerSandbox:
    """Runs the runner inside a container: no network, read-only root filesystem,
    no capabilities, non-root user, memory/CPU/pids limits. Nothing from the host is
    mounted except runner.py (read-only): all data reaches the code through helpers
    running in the host, so the container can read neither Drive nor repos directly."""

    def __init__(self, settings: SandboxSettings | None = None, docker_bin: str = "docker"):
        self.settings = settings or SandboxSettings()
        self.docker = docker_bin

    @staticmethod
    def available() -> bool:
        if not shutil.which("docker"):
            return False
        try:
            return subprocess.run(["docker", "info"], capture_output=True, timeout=10).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def command(self, name: str) -> list[str]:
        s = self.settings
        return [
            self.docker, "run", "--rm", "-i", "--name", name,
            "--network", "none", "--read-only", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--user", "65534:65534",
            "--memory", f"{s.memory_mb}m", "--memory-swap", f"{s.memory_mb}m",
            "--cpus", "1", "--pids-limit", "64",
            "-v", f"{RUNNER.resolve().as_posix()}:/sandbox/runner.py:ro",
            s.docker_image, "python", "-I", "-S", "-B", "/sandbox/runner.py",
        ]

    def run(self, code: str, *, dispatch: Dispatch, manifest: list[dict],
            allow_read: Sequence[str] = ()) -> SandboxResult:
        if len(code) > self.settings.max_code_chars:
            return SandboxResult(ok=False, error_type="CodeTooLong",
                                 error=f"code exceeds {self.settings.max_code_chars} chars")
        name = f"brain-sbx-{uuid.uuid4().hex[:12]}"
        try:
            proc = subprocess.Popen(self.command(name), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE)
        except FileNotFoundError:
            return SandboxResult(ok=False, error_type="DockerUnavailable", error="docker binary not found")

        def stop_container() -> None:
            subprocess.run([self.docker, "kill", name], capture_output=True, timeout=15)

        # allow_read is irrelevant here: no host paths are mounted.
        res = drive(proc, code, dispatch=dispatch, manifest=manifest, settings=self.settings,
                    on_timeout=stop_container)
        if res.error_type in ("Crashed", "Killed"):
            stop_container()
        return res
