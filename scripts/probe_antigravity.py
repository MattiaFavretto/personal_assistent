#!/usr/bin/env python3
"""Spike: find out how the Antigravity CLI can be driven non-interactively.

Tries the likely invocation styles with a tiny prompt, in an empty temp directory,
and reports for each: exit code, duration, whether the marker came back, and the
raw stdout/stderr (repr, so decoration such as ANSI codes is visible).

  python scripts/probe_antigravity.py [--command agy] [--timeout 90] [--big] [--json-out FILE]

Uses stdlib only. Each style makes one real model call (tiny prompt).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time

MARKER = "PONG-4417"
PROMPT = f"Reply with exactly this token and nothing else: {MARKER}"


def styles(cmd: str, prompt: str) -> list[tuple[str, list[str], str | None]]:
    return [
        ("A: -p <prompt> (arg)", [cmd, "-p", prompt], None),
        ("B: -p with prompt on stdin", [cmd, "-p"], prompt),
        ("C: --print <prompt> --output-format json", [cmd, "--print", prompt, "--output-format", "json"], None),
        ("D: -p <prompt> --model default", [cmd, "-p", prompt, "--model", "default"], None),
        ("E: positional <prompt> (expected interactive)", [cmd, prompt], None),
        ("H: prompt on stdin, no flags", [cmd], prompt),
        ("I: prompt on stdin + --output-format json", [cmd, "--output-format", "json"], prompt),
    ]


def run(name, argv, stdin, timeout):
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="probe-agy-") as cwd:
        try:
            p = subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=timeout, cwd=cwd)
            res = {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr, "timeout": False}
        except subprocess.TimeoutExpired as e:
            res = {"rc": None, "stdout": (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""),
                   "stderr": "", "timeout": True}
        except OSError as e:
            res = {"rc": None, "stdout": "", "stderr": str(e), "timeout": False}
    res.update(style=name, seconds=round(time.monotonic() - t0, 1),
               works=bool(res["rc"] == 0 and MARKER in res["stdout"]))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--command", default="agy")
    ap.add_argument("--timeout", type=float, default=90)
    ap.add_argument("--big", action="store_true", help="also test a ~100k-char prompt (arg vs stdin)")
    ap.add_argument("--json-out")
    a = ap.parse_args()
    if not shutil.which(a.command):
        print(f"command not found: {a.command}")
        return 2
    results = [run(n, argv, stdin, a.timeout) for n, argv, stdin in styles(a.command, PROMPT)]
    if a.big:
        filler = "Ignore this filler line.\n" * 4000
        big = filler + PROMPT
        results.append(run("F: -p <100k prompt> (arg)", [a.command, "-p", big], None, a.timeout))
        results.append(run("G: -p with 100k prompt on stdin", [a.command, "-p"], big, a.timeout))
        results.append(run("J: 100k prompt on stdin + json", [a.command, "--output-format", "json"], big, a.timeout))
    for r in results:
        print(f"\n=== {r['style']}\n  works={r['works']} rc={r['rc']} timeout={r['timeout']} {r['seconds']}s")
        print(f"  stdout={r['stdout'][:400]!r}\n  stderr={r['stderr'][:400]!r}")
    print("\nSUMMARY: " + ", ".join(f"{r['style'].split(':')[0]}={'OK' if r['works'] else 'no'}" for r in results))
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(results, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
