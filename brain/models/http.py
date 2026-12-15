"""Tiny stdlib HTTP helper (JSON + SSE) shared by the API adapters."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Iterator

from .types import AdapterError


def _open(url: str, payload: dict, headers: dict, timeout: float):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", **headers})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        body = e.read(2000).decode("utf-8", "replace")
        raise AdapterError(f"HTTP {e.code} from {url.split('?')[0]}: {body[:500]}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise AdapterError(f"cannot reach {url.split('?')[0]}: {getattr(e, 'reason', e)}") from None


def post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    with _open(url, payload, headers, timeout) as r:
        try:
            return json.loads(r.read().decode("utf-8"))
        except ValueError:
            raise AdapterError("response is not valid JSON") from None


def post_sse(url: str, payload: dict, headers: dict, timeout: float) -> Iterator[dict]:
    """Yield decoded `data:` JSON events of a server-sent-events response."""
    with _open(url, payload, headers, timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                yield json.loads(data)
            except ValueError:
                continue
