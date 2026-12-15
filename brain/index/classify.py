"""Classify files by extension (PDF refinement happens in extract.py)."""
from __future__ import annotations

from pathlib import PurePosixPath

NOTE_EXTS = {".md", ".markdown", ".txt", ".rst", ".org"}
CODE_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".h", ".cpp", ".hpp", ".cs", ".go",
    ".rs", ".rb", ".php", ".kt", ".swift", ".sh", ".bat", ".ps1", ".sql", ".html", ".css",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml", ".ipynb", ".tex", ".r", ".m",
    ".v", ".vhd", ".asm", ".s", ".ino",
}
DOC_EXTS = {
    ".doc", ".docx", ".odt", ".rtf", ".ppt", ".pptx", ".odp", ".xls", ".xlsx", ".ods",
    ".csv", ".epub",
}
TEXT_EXTS = NOTE_EXTS | CODE_EXTS | {".csv"}  # extensions whose text we extract


def classify(name: str) -> tuple[str, str]:
    """Return (kind, ext). PDFs return 'pdf_text' provisionally."""
    ext = PurePosixPath(name).suffix.lower()
    if ext in NOTE_EXTS:
        return "note", ext
    if ext in CODE_EXTS:
        return "code", ext
    if ext == ".pdf":
        return "pdf_text", ext
    if ext in DOC_EXTS:
        return "doc", ext
    return "other", ext
