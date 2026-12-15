"""Conversation state and context management (truncation + compression)."""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Callable

from brain.config.schema import AgentSettings
from brain.models.types import Message, estimate_tokens, messages_tokens

log = logging.getLogger("brain.agent")

TOOL_KINDS = ("tool", "evidence")


def truncate_middle(text: str, limit: int) -> str:
    """Keep head and tail, cut the middle with a marker."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    cut = len(text) - head - tail
    return f"{text[:head]}\n[... truncated {cut} chars ...]\n{text[-tail:] if tail else ''}"


@dataclass
class Turn:
    role: str      # "user" | "assistant" (tool results are sent with role user)
    kind: str      # "user" | "assistant" | "tool" | "evidence"
    content: str
    exchange: int  # index of the user request this turn belongs to
    meta: dict = field(default_factory=dict)


class Conversation:
    """Full, lossless record of a chat; what is *sent* is decided by ContextManager."""

    def __init__(self) -> None:
        self.turns: list[Turn] = []
        self.archived: list[Turn] = []   # turns folded into `summary` (kept for storage/audit)
        self.summary: str = ""
        self.exchange = -1

    def add_user(self, text: str) -> None:
        self.exchange += 1
        self.turns.append(Turn("user", "user", text, self.exchange))

    def add_assistant(self, text: str, **meta) -> None:
        self.turns.append(Turn("assistant", "assistant", text, self.exchange, meta))

    def add_tool(self, text: str, **meta) -> None:
        self.turns.append(Turn("user", "tool", text, self.exchange, meta))

    def add_evidence(self, text: str, **meta) -> None:
        self.turns.append(Turn("user", "evidence", text, self.exchange, meta))

    def copy(self) -> "Conversation":
        c = Conversation()
        c.turns, c.archived = list(self.turns), list(self.archived)
        c.summary, c.exchange = self.summary, self.exchange
        return c

    def to_dict(self) -> dict:
        return {"summary": self.summary, "exchange": self.exchange,
                "turns": [asdict(t) for t in self.turns], "archived": [asdict(t) for t in self.archived]}

    @classmethod
    def from_dict(cls, d: dict) -> "Conversation":
        c = cls()
        c.summary, c.exchange = d.get("summary", ""), d.get("exchange", -1)
        c.turns = [Turn(**t) for t in d.get("turns", [])]
        c.archived = [Turn(**t) for t in d.get("archived", [])]
        return c


Summarizer = Callable[[str, str], str]  # (previous_summary, older_turns_text) -> new summary


def fallback_summary(previous: str, older_text: str, limit: int) -> str:
    """Deterministic compaction used when no summarizer is available or it fails."""
    merged = (previous + "\n" if previous else "") + truncate_middle(older_text, limit)
    return truncate_middle(merged, limit)


class ContextManager:
    def __init__(self, settings: AgentSettings, summarizer: Summarizer | None = None):
        self.s = settings
        self.summarizer = summarizer

    # ---- rendering ----------------------------------------------------------
    def render(self, conv: Conversation, system: list[Message]) -> list[Message]:
        """Stable prefix first (system messages), then running summary, then the turns.
        Old tool outputs are cut to a small budget; the latest ones keep a larger one."""
        msgs = list(system)
        if conv.summary:
            msgs.append(Message("system", "Summary of the earlier part of this conversation "
                                          "(older turns were compressed):\n" + conv.summary))
        tool_idx = [i for i, t in enumerate(conv.turns) if t.kind in TOOL_KINDS]
        recent = set(tool_idx[-self.s.keep_recent_tool_outputs:])
        for i, t in enumerate(conv.turns):
            content = t.content
            if t.kind in TOOL_KINDS:
                limit = self.s.tool_output_recent_chars if i in recent else self.s.tool_output_old_chars
                content = truncate_middle(content, limit)
            msgs.append(Message(t.role, content))  # type: ignore[arg-type]
        return msgs

    def history_tokens(self, conv: Conversation, system: list[Message]) -> int:
        return messages_tokens(self.render(conv, system)) - messages_tokens(system)

    # ---- compression --------------------------------------------------------
    def compress_if_needed(self, conv: Conversation, system: list[Message]) -> bool:
        """If the rendered history exceeds the threshold, fold all but the most recent
        exchanges into the running summary. Returns True if compression happened."""
        if self.history_tokens(conv, system) <= self.s.compress_threshold_tokens:
            return False
        exchanges = sorted({t.exchange for t in conv.turns})
        keep = set(exchanges[-self.s.keep_recent_turns:])
        older = [t for t in conv.turns if t.exchange not in keep]
        if not older:
            return False  # one long exchange: only truncation can help
        older_text = "\n\n".join(
            f"[{t.kind}] " + truncate_middle(t.content, self.s.tool_output_old_chars if t.kind in TOOL_KINDS
                                             else 4 * self.s.tool_output_old_chars)
            for t in older)
        new_summary = ""
        if self.summarizer is not None:
            try:
                new_summary = self.summarizer(conv.summary, older_text).strip()
            except Exception as e:  # compression must never break the chat
                log.warning("summarizer failed (%s); using deterministic fallback", e)
        if not new_summary:
            new_summary = fallback_summary(conv.summary, older_text, self.s.summary_max_chars)
        conv.summary = truncate_middle(new_summary, self.s.summary_max_chars)
        conv.archived.extend(older)
        conv.turns = [t for t in conv.turns if t.exchange in keep]
        log.info("context compressed: %d turns folded into summary (%d tokens), %d turns kept verbatim",
                 len(older), estimate_tokens(conv.summary), len(conv.turns))
        return True
