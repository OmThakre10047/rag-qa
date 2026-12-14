"""Step 2: split page text into overlapping, sentence-aligned chunks."""
from __future__ import annotations
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from .loader import PageText
_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")
@dataclass
class Chunk:
    chunk_id: str
    source: str
    page: int
    text: str
    def to_dict(self) -> dict:
        return asdict(self)
    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)
def _hard_split(s: str, size: int) -> list[str]:
    return [s[i : i + size] for i in range(0, len(s), size)]

def split_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")

    sentences = []
    for s in _SPLIT.split(text):
        s = s.strip()
        if not s:
            continue

        if len(s) > size:
            sentences.extend(_hard_split(s, size))
        else:
            sentences.append(s)

    chunks = []
    current = []
    cur_len = 0

    for s in sentences:
        add = len(s) + (1 if current else 0)

        if current and cur_len + add > size:
            chunks.append(" ".join(current))

            # Keep the last sentences as overlap.
            tail = []
            tail_len = 0

            for prev in reversed(current):
                extra = len(prev) + (1 if tail else 0)
                if tail_len + extra > overlap:
                    break
                tail.insert(0, prev)
                tail_len += extra

            current = tail
            cur_len = tail_len

        add = len(s) + (1 if current else 0)

        # If overlap leaves insufficient room, discard it.
        if cur_len + add > size:
            current = []
            cur_len = 0
            add = len(s)

        current.append(s)
        cur_len += add

    if current:
        chunks.append(" ".join(current))

    return chunks

def chunk_pages(pages: list[PageText], size: int = 800, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []

    for p in pages:
        stem = Path(p.source).stem

        for i, piece in enumerate(split_text(p.text, size, overlap)):
            chunks.append(
                Chunk(f"{stem}-p{p.page}-c{i}", p.source, p.page, piece)
            )

    return chunks
