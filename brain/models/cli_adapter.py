"""AntigravityCLIAdapter: drives the local ``agy`` CLI as a plain chat model.

Findings from scripts/probe_antigravity.py (see README): the prompt goes on stdin
(no flags) and ``--output-format json`` returns
{"status","response","usage":{input_tokens,output_tokens,cache_read_tokens,...}}.
``-p <prompt>`` also works but is limited by the OS argument size and ``-p`` does not
read stdin. The CLI is an agent with its own tools and system prompt, so we run it in
an empty temporary directory and tell it not to use tools. No prompt caching control.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from typing import Callable

from brain.credentials import scrub

from .types import AdapterError, Completion, Image, Message, Usage, estimate_tokens

ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\r(?!\n)")
CHROME_LINE = re.compile(r"^\s*(?:[⠁-⣿|/\\-]\s+)?(?:thinking|working|generating)\.{0,3}\s*$", re.I)

PREAMBLE = (
    "You are acting as a plain chat model. Do NOT use any tools, do not read or write files, "
    "do not run commands. Follow the system instructions below and answer the conversation "
    "as the assistant."
)


def serialize_messages(messages: list[Message]) -> str:
    """Single text prompt with explicit role delimiters."""
    parts = [PREAMBLE]
    for m in messages:
        parts.append(f"<<<{m.role.upper()}>>>\n{m.content.strip()}")
    parts.append("<<<ASSISTANT>>>\n(write your reply to the last message above; reply with the answer only)")
    return "\n\n".join(parts)


def strip_decoration(text: str) -> str:
    """Remove ANSI escapes, spinner/status lines and surrounding blank lines."""
    text = ANSI.sub("", text)
    lines = [ln for ln in text.splitlines() if not CHROME_LINE.match(ln)]
    return "\n".join(lines).strip()


class AntigravityCLIAdapter:
    capabilities: frozenset[str] = frozenset()  # no vision, no tools, no prompt caching

    def __init__(self, *, command: list[str] | str = "agy", timeout_s: float = 300.0,
                 output_format: str = "json", extra_args: list[str] | None = None,
                 prompt_via: str = "stdin", **_ignored):
        self.command = [command] if isinstance(command, str) else list(command)
        self.timeout_s = timeout_s
        if output_format not in ("json", "text"):
            raise AdapterError("output_format must be 'json' or 'text'")
        if prompt_via not in ("stdin", "arg"):
            raise AdapterError("prompt_via must be 'stdin' or 'arg'")
        self.output_format = output_format
        self.extra_args = list(extra_args or [])
        self.prompt_via = prompt_via

    def build_argv(self, model: str, prompt: str) -> list[str]:
        argv = list(self.command)
        if self.output_format == "json":
            argv += ["--output-format", "json"]
        if model and model != "default":
            argv += ["--model", model]
        argv += self.extra_args
        if self.prompt_via == "arg":
            argv += ["-p", prompt]
        return argv

    def complete(self, messages: list[Message], *, model: str = "default", max_tokens: int = 0,
                 temperature: float | None = None, images: list[Image] | None = None,
                 on_text: Callable[[str], None] | None = None) -> Completion:
        if images:
            raise AdapterError("the Antigravity CLI adapter does not support images")
        prompt = serialize_messages(messages)
        argv = self.build_argv(model, prompt)
        try:
            with tempfile.TemporaryDirectory(prefix="brain-agy-") as cwd:
                p = subprocess.run(argv, input=prompt if self.prompt_via == "stdin" else None,
                                   capture_output=True, text=True, timeout=self.timeout_s, cwd=cwd,
                                   encoding="utf-8", errors="replace")
        except FileNotFoundError:
            raise AdapterError(f"CLI not found: {self.command[0]!r} (is it installed and on PATH?)") from None
        except subprocess.TimeoutExpired:
            raise AdapterError(f"CLI timed out after {self.timeout_s:g}s") from None
        except OSError as e:
            raise AdapterError(f"cannot run CLI: {e}") from None
        if p.returncode != 0:
            tail = strip_decoration(p.stderr or p.stdout)[-600:]
            raise AdapterError(f"CLI exited with code {p.returncode}: {tail}")
        text, usage, raw = self._parse(p.stdout, prompt)
        if not text:
            raise AdapterError("CLI returned an empty answer")
        if on_text:
            on_text(text)
        return Completion(text, usage, raw)

    def _parse(self, stdout: str, prompt: str) -> tuple[str, Usage, object]:
        if self.output_format == "json":
            try:
                data = json.loads(strip_decoration(stdout))
            except ValueError:
                data = None
            if isinstance(data, dict) and "response" in data:
                if str(data.get("status", "SUCCESS")).upper() not in ("SUCCESS", "OK"):
                    raise AdapterError(f"CLI reported status {data.get('status')}")
                u = data.get("usage") or {}
                usage = Usage(u.get("input_tokens", 0) or 0,
                              (u.get("output_tokens", 0) or 0) + (u.get("thinking_tokens", 0) or 0),
                              u.get("cache_read_tokens", 0) or 0)
                return strip_decoration(str(data["response"])), usage, data
        # plain text (or unparsable JSON): estimate usage
        text = strip_decoration(stdout)
        return text, Usage(estimate_tokens(prompt), estimate_tokens(text), 0, estimated=True), stdout
