"""Secret lookup: environment variable first, then the OS keyring (if installed).

Secrets are never logged, indexed or put into prompts. Callers must scrub them
from any error text before showing it (see ``scrub``).
"""
from __future__ import annotations

import os

KEYRING_SERVICE = "brain"


def get_secret(name: str) -> str | None:
    val = os.environ.get(name)
    if val:
        return val
    try:
        import keyring  # optional dependency

        return keyring.get_password(KEYRING_SERVICE, name) or None
    except Exception:
        return None


def scrub(text: str, secrets: list[str | None]) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text
