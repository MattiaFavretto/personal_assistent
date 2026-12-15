"""Cheap text extraction (no models). Bounded by the excerpt limit."""
from __future__ import annotations

from pathlib import Path

from brain.config.schema import ScanSettings
from brain.fs.storage import Storage

from .classify import TEXT_EXTS


def extract_plain(path: Path, storage: Storage, limit: int) -> str:
    # 4 bytes/char upper bound for UTF-8; we only read what we can keep.
    with storage.open_binary(path) as f:
        data = f.read(limit * 4)
    if b"\x00" in data[:4096]:  # binary masquerading as text
        return ""
    return data.decode("utf-8", errors="replace")[:limit]


def inspect_pdf(path: Path, settings: ScanSettings) -> tuple[str, str]:
    """Return (kind, text). kind is pdf_text or pdf_handwritten.

    Heuristic: sample pages evenly; average extractable characters per page below
    ``pdf_min_chars_per_page`` means no real text layer (handwritten / scanned).
    Raises on unreadable files.
    """
    import pymupdf

    with pymupdf.open(path) as doc:
        n = doc.page_count
        if n == 0:
            return "pdf_handwritten", ""
        k = min(settings.pdf_sample_pages, n)
        idx = sorted({round(i * (n - 1) / max(k - 1, 1)) for i in range(k)})
        chars = sum(len(doc[i].get_text("text").strip()) for i in idx)
        if chars / len(idx) < settings.pdf_min_chars_per_page:
            return "pdf_handwritten", ""
        parts: list[str] = []
        total = 0
        for page in doc:
            t = page.get_text("text").strip()
            if t:
                parts.append(t)
                total += len(t)
            if total >= settings.max_excerpt_chars:
                break
        return "pdf_text", "\n".join(parts)[: settings.max_excerpt_chars]


def extract(path: Path, kind: str, ext: str, storage: Storage, settings: ScanSettings) -> tuple[str, str, str]:
    """Return (kind, text, note). ``note`` is non-empty if extraction failed."""
    try:
        if ext == ".pdf":
            k, text = inspect_pdf(path, settings)
            return k, text, ""
        if ext in TEXT_EXTS:
            return kind, extract_plain(path, storage, settings.max_excerpt_chars), ""
    except Exception as e:  # corrupt PDF, permission, ...
        return ("other" if ext == ".pdf" else kind), "", f"extraction failed: {e}"
    return kind, "", ""
