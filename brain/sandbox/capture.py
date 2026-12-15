"""Bounded output capture: keeps head and tail, truncates the middle."""
from __future__ import annotations

import codecs
from collections import deque


class BoundedCapture:
    def __init__(self, cap: int):
        self.cap = cap
        self.head_cap = cap // 2
        self.tail_cap = cap - self.head_cap
        self.head: list[str] = []
        self._head_len = 0
        self.tail: deque[str] = deque()
        self._tail_len = 0
        self.total = 0
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed_bytes(self, data: bytes, final: bool = False) -> None:
        self.feed(self._dec.decode(data, final))

    def feed(self, text: str) -> None:
        if not text:
            return
        self.total += len(text)
        if self._head_len < self.head_cap:
            take = text[: self.head_cap - self._head_len]
            self.head.append(take)
            self._head_len += len(take)
            text = text[len(take):]
        if text:
            if len(text) > self.tail_cap:
                text = text[-self.tail_cap:]
                self.tail.clear()
                self._tail_len = 0
            self.tail.append(text)
            self._tail_len += len(text)
            while self._tail_len - len(self.tail[0]) >= self.tail_cap:
                self._tail_len -= len(self.tail.popleft())

    @property
    def truncated(self) -> bool:
        return self.total > self.cap

    def text(self) -> str:
        head = "".join(self.head)
        if not self.truncated:
            return head + "".join(self.tail)
        tail = "".join(self.tail)[-self.tail_cap:]
        cut = self.total - len(head) - len(tail)
        return f"{head}\n[... truncated {cut} chars ...]\n{tail}"
