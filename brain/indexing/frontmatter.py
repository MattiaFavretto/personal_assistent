"""YAML front matter helpers for generated markdown files (INDEX.md, transcripts, repos)."""
from __future__ import annotations

import re
import yaml


def render_frontmatter(meta: dict, body: str) -> str:
    """Serialize ``meta`` as YAML front matter followed by ``body``."""
    dumped = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
    clean_body = body.lstrip("\n")
    return f"---\n{dumped}\n---\n\n{clean_body}".rstrip() + "\n"


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Parse leading YAML front matter. Returns ({}, text) if missing or invalid."""
    if not text.startswith("---\n") and not text.startswith("---\r\n"):
        return {}, text
    lines = text.splitlines(keepends=True)
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}, text
    raw_yaml = "".join(lines[1:end_idx])
    body = "".join(lines[end_idx + 1 :])
    try:
        parsed = yaml.safe_load(raw_yaml)
    except yaml.YAMLError:
        return {}, text
    if not isinstance(parsed, dict):
        return {}, text
    return parsed, body.lstrip("\r\n")


def extract_section(body: str, heading: str) -> str:
    """Return the content under ``## <heading>`` up to the next ``## `` heading."""
    pattern = re.compile(rf"^##\s+{re.escape(heading)}\s*$", re.MULTILINE | re.IGNORECASE)
    m = pattern.search(body)
    if not m:
        return ""
    rest = body[m.end() :]
    nxt = re.search(r"^##\s+", rest, re.MULTILINE)
    section = rest[: nxt.start()] if nxt else rest
    return section.strip()


def one_line(text: str, max_chars: int = 240) -> str:
    """Collapse whitespace/newlines to a single clean line."""
    line = " ".join(text.split())
    if len(line) <= max_chars:
        return line
    return line[: max_chars - 3].rstrip() + "..."
