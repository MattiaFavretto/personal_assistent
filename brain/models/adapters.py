"""API adapters: Anthropic, OpenAI, OpenAI-compatible, plus a scripted FakeAdapter."""
from __future__ import annotations

import base64
from typing import Callable

from brain.credentials import get_secret, scrub

from .http import post_json, post_sse
from .types import AdapterError, Completion, Image, Message, Usage, estimate_tokens


def _split_system(messages: list[Message]) -> tuple[list[Message], list[Message]]:
    system = [m for m in messages if m.role == "system"]
    rest = [m for m in messages if m.role != "system"]
    if not rest:
        raise AdapterError("no user/assistant messages to send")
    return system, rest


def merge_consecutive(messages: list[Message]) -> list[Message]:
    """Merge neighbouring messages of the same role (Anthropic needs alternation)."""
    out: list[Message] = []
    for m in messages:
        if out and out[-1].role == m.role:
            out[-1] = Message(m.role, out[-1].content + "\n\n" + m.content)
        else:
            out.append(Message(m.role, m.content))
    return out


class _ApiBase:
    capabilities: frozenset[str] = frozenset()
    env_key: str | None = None

    def __init__(self, *, base_url: str, api_key: str | None = None, api_key_env: str | None = None,
                 stream: bool = False, timeout_s: float = 120.0, vision: bool | None = None,
                 extra_headers: dict | None = None):
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.api_key_env = api_key_env or self.env_key
        self.stream = stream
        self.timeout_s = timeout_s
        self.extra_headers = extra_headers or {}
        caps = set(self.capabilities) | {"streaming"}
        if vision is True:
            caps.add("vision")
        elif vision is False:
            caps.discard("vision")
        self.capabilities = frozenset(caps)

    def _key(self) -> str | None:
        return self._api_key or (get_secret(self.api_key_env) if self.api_key_env else None)

    def _fail(self, e: Exception) -> AdapterError:
        return AdapterError(scrub(str(e), [self._key()]))

    @staticmethod
    def _b64(img: Image) -> str:
        return base64.b64encode(img.data).decode()


class AnthropicAdapter(_ApiBase):
    capabilities = frozenset({"vision", "caching"})
    env_key = "ANTHROPIC_API_KEY"
    API_VERSION = "2023-06-01"

    def __init__(self, **kw):
        kw.setdefault("base_url", "https://api.anthropic.com")
        super().__init__(**kw)

    def build_payload(self, messages, model, max_tokens, temperature, images, stream) -> dict:
        system, rest = _split_system(messages)
        payload: dict = {"model": model, "max_tokens": max_tokens}
        if system:
            blocks = []
            for m in system:
                b: dict = {"type": "text", "text": m.content}
                if m.cache:
                    b["cache_control"] = {"type": "ephemeral"}
                blocks.append(b)
            payload["system"] = blocks
        msgs = [{"role": m.role, "content": m.content} for m in merge_consecutive(rest)]
        if images:
            if msgs[-1]["role"] != "user":
                raise AdapterError("images must accompany a user message")
            content = [{"type": "image", "source": {"type": "base64", "media_type": i.media_type,
                                                    "data": self._b64(i)}} for i in images]
            content.append({"type": "text", "text": msgs[-1]["content"]})
            msgs[-1]["content"] = content
        payload["messages"] = msgs
        if temperature is not None:
            payload["temperature"] = temperature
        if stream:
            payload["stream"] = True
        return payload

    def _headers(self) -> dict:
        key = self._key()
        if not key:
            raise AdapterError(f"missing API key: set {self.api_key_env}")
        return {"x-api-key": key, "anthropic-version": self.API_VERSION, **self.extra_headers}

    @staticmethod
    def _usage(u: dict) -> Usage:
        cached = u.get("cache_read_input_tokens", 0) or 0
        # Anthropic reports uncached input separately; count the whole prompt as input.
        total_in = (u.get("input_tokens", 0) or 0) + cached + (u.get("cache_creation_input_tokens", 0) or 0)
        return Usage(total_in, u.get("output_tokens", 0) or 0, cached)

    def complete(self, messages, *, model, max_tokens, temperature=None, images=None, on_text=None) -> Completion:
        url = f"{self.base_url}/v1/messages"
        try:
            headers = self._headers()
            if self.stream:
                try:
                    return self._complete_stream(url, headers, messages, model, max_tokens, temperature, images, on_text)
                except AdapterError as e:
                    if getattr(e, "started", False):
                        raise
                    # non-streaming fallback (e.g. proxy without SSE support)
            data = post_json(url, self.build_payload(messages, model, max_tokens, temperature, images, False),
                             headers, self.timeout_s)
            text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
            if on_text and text:
                on_text(text)
            return Completion(text, self._usage(data.get("usage", {})), data, data.get("stop_reason"))
        except AdapterError as e:
            raise self._fail(e) from None

    def _complete_stream(self, url, headers, messages, model, max_tokens, temperature, images, on_text):
        parts: list[str] = []
        usage: dict = {}
        stop = None
        try:
            for ev in post_sse(url, self.build_payload(messages, model, max_tokens, temperature, images, True),
                               headers, self.timeout_s):
                t = ev.get("type")
                if t == "message_start":
                    usage.update(ev.get("message", {}).get("usage", {}))
                elif t == "content_block_delta" and ev.get("delta", {}).get("type") == "text_delta":
                    piece = ev["delta"]["text"]
                    parts.append(piece)
                    if on_text:
                        on_text(piece)
                elif t == "message_delta":
                    usage.update(ev.get("usage", {}))
                    stop = ev.get("delta", {}).get("stop_reason", stop)
                elif t == "error":
                    raise AdapterError(f"stream error: {ev.get('error')}")
        except AdapterError as e:
            e.started = bool(parts)  # type: ignore[attr-defined]
            raise
        return Completion("".join(parts), self._usage(usage), {"usage": usage}, stop)


class OpenAIAdapter(_ApiBase):
    """OpenAI chat completions. Prompt caching is automatic on stable prefixes."""
    capabilities = frozenset({"vision", "caching"})
    env_key = "OPENAI_API_KEY"

    def __init__(self, **kw):
        kw.setdefault("base_url", "https://api.openai.com/v1")
        super().__init__(**kw)

    def build_payload(self, messages, model, max_tokens, temperature, images, stream) -> dict:
        msgs = [{"role": m.role, "content": m.content} for m in messages]
        if not any(m["role"] != "system" for m in msgs):
            raise AdapterError("no user/assistant messages to send")
        if images:
            last = msgs[-1]
            if last["role"] != "user":
                raise AdapterError("images must accompany a user message")
            last["content"] = [{"type": "text", "text": last["content"]}] + [
                {"type": "image_url",
                 "image_url": {"url": f"data:{i.media_type};base64,{self._b64(i)}"}} for i in images]
        payload: dict = {"model": model, "messages": msgs, self.max_tokens_field: max_tokens}
        if temperature is not None:
            payload["temperature"] = temperature
        if stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        return payload

    max_tokens_field = "max_completion_tokens"

    def _headers(self) -> dict:
        h = dict(self.extra_headers)
        key = self._key()
        if key:
            h["Authorization"] = f"Bearer {key}"
        elif self.requires_key:
            raise AdapterError(f"missing API key: set {self.api_key_env}")
        return h

    requires_key = True

    @staticmethod
    def _usage(u: dict) -> Usage:
        cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)) or 0
        return Usage(u.get("prompt_tokens", 0) or 0, u.get("completion_tokens", 0) or 0, cached)

    def complete(self, messages, *, model, max_tokens, temperature=None, images=None, on_text=None) -> Completion:
        url = f"{self.base_url}/chat/completions"
        try:
            headers = self._headers()
            if self.stream:
                try:
                    return self._complete_stream(url, headers, messages, model, max_tokens, temperature, images, on_text)
                except AdapterError as e:
                    if getattr(e, "started", False):
                        raise
            data = post_json(url, self.build_payload(messages, model, max_tokens, temperature, images, False),
                             headers, self.timeout_s)
            try:
                choice = data["choices"][0]
                text = choice["message"].get("content") or ""
            except (KeyError, IndexError, TypeError):
                raise AdapterError("unexpected response shape (no choices)") from None
            if on_text and text:
                on_text(text)
            return Completion(text, self._usage(data.get("usage") or {}), data, choice.get("finish_reason"))
        except AdapterError as e:
            raise self._fail(e) from None

    def _complete_stream(self, url, headers, messages, model, max_tokens, temperature, images, on_text):
        parts: list[str] = []
        usage: dict = {}
        stop = None
        try:
            for ev in post_sse(url, self.build_payload(messages, model, max_tokens, temperature, images, True),
                               headers, self.timeout_s):
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        parts.append(piece)
                        if on_text:
                            on_text(piece)
                    stop = ch.get("finish_reason") or stop
        except AdapterError as e:
            e.started = bool(parts)  # type: ignore[attr-defined]
            raise
        return Completion("".join(parts), self._usage(usage), {"usage": usage}, stop)


class OpenAICompatAdapter(OpenAIAdapter):
    """Any OpenAI-compatible endpoint (Ollama, LM Studio, vLLM, OpenRouter, Gemini's
    compat endpoint, ...). No key required; vision and caching are opt-in."""
    capabilities = frozenset()
    env_key = None
    requires_key = False
    max_tokens_field = "max_tokens"

    def __init__(self, **kw):
        if not kw.get("base_url"):
            raise AdapterError("openai_compat needs base_url (e.g. http://localhost:11434/v1)")
        super().__init__(**kw)


class FakeAdapter:
    """Scripted adapter for tests. ``script`` items are strings, Completions, or
    callables ``(messages) -> str | Completion``; exceptions in the list are raised."""
    capabilities = frozenset({"vision", "caching", "streaming"})

    def __init__(self, script=(), *, tokens_per_char: float = 0.25, vision: bool = True):
        self.script = list(script)
        self.calls: list[dict] = []
        self.tokens_per_char = tokens_per_char
        if not vision:
            self.capabilities = frozenset({"caching", "streaming"})

    def complete(self, messages, *, model="fake", max_tokens=1000, temperature=None, images=None,
                 on_text=None) -> Completion:
        self.calls.append({"messages": list(messages), "model": model, "max_tokens": max_tokens,
                           "temperature": temperature, "images": images})
        if not self.script:
            raise AdapterError("FakeAdapter script exhausted")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            item = item(messages)
        if isinstance(item, str):
            n_in = int(sum(len(m.content) for m in messages) * self.tokens_per_char)
            item = Completion(item, Usage(n_in, max(1, int(len(item) * self.tokens_per_char))))
        if on_text:
            on_text(item.text)
        return item
