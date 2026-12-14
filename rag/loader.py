"""Step 1: read files and turn them into clean text, page by page."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".pdf", ".txt", ".md"}

@dataclass
class PageText:
    source: str
    page: int
    text: str

def clean_text(text: str) -> str:
    """Fix the usual PDF-extraction damage without destroying paragraph breaks."""
    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text) # collapse spaces/tabs
    text = re.sub(r" ?\n ?", "\n", text) # trim around newlines
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text) # single newline -> space (soft wrap)
    text = re.sub(r"\n{3,}", "\n\n", text) # max one blank line
    return text.strip()

def _load_pdf(path: Path) -> list[PageText]:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append(PageText(path.name, i, text))
        return pages

def _load_plain(path: Path) -> list[PageText]:
    text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
    return [PageText(path.name, 1, text)]

def load_file(path: str | Path) -> list[PageText]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(path)
    if ext in {".txt", ".md"}:
        return _load_plain(path)
    raise ValueError(f"Unsupported file type: {ext}")

def load_directory(directory: str | Path) -> list[PageText]:
    pages: list[PageText] = []
    for path in sorted(Path(directory).iterdir()):
        if path.suffix.lower() in SUPPORTED:
            pages.extend(load_file(path))
    return pages
