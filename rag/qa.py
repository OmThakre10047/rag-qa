"""Step 8: grounded prompting, citation extraction, and answer verification."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .bm25_store import tokenize

NOT_FOUND = "I could not find the answer in the provided documents."

SYSTEM_PROMPT = f"""You are a careful question-answering assistant for a document collection.
Rules:
1. Use ONLY the numbered context passages given by the user. Do not use outside knowledge.
2. After every sentence that states a fact, add citation markers such as [1] or [2][3],
   where each number is the passage that supports that sentence.
3. Never cite a number that is not in the context. Never invent facts, numbers, or quotes.
4. If the context does not contain the answer, reply exactly: "{NOT_FOUND}"
5. Be concise and precise."""

WEAK_SUPPORT = 0.30
_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SENT_SPLIT = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z])")


@dataclass
class Answer:
    question: str
    text: str
    citations: list[dict] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    coverage: float = 0.0         # share of sentences that carry a valid citation
    grounding: float = 0.0        # mean lexical support of cited sentences by their sources
    weak_sentences: list[str] = field(default_factory=list)
    abstained: bool = False
    hits: list[Any] = field(default_factory=list)


def build_context(hits) -> str:
    return "\n\n".join(
        f"[{i}] (source: {h.chunk.source}, page {h.chunk.page})\n{h.chunk.text}"
        for i, h in enumerate(hits, start=1)
    )


def build_user_prompt(question: str, hits) -> str:
    return (
        f"Context passages:\n\n{build_context(hits)}\n\n"
        f"Question: {question}\n\nAnswer (with [n] citations):"
    )


def extract_citations(text: str) -> list[int]:
    """Return cited passage numbers in order of first appearance, without duplicates."""
    seen: list[int] = []
    for group in _CITE.findall(text):
        for num in group.split(","):
            n = int(num.strip())
            if n not in seen:
                seen.append(n)
    return seen


def strip_citations(text: str) -> str:
    return _CITE.sub("", text)


def verify_answer(text: str, hits) -> dict:
    n = len(hits)
    cited = extract_citations(text)
    invalid = [c for c in cited if c < 1 or c > n]
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]

    covered, supports, weak = 0, [], []
    for s in sentences:
        nums = [c for c in extract_citations(s) if 1 <= c <= n]
        if not nums:
            continue
        covered += 1
        tokens = set(tokenize(strip_citations(s)))
        if not tokens:
            continue
        best = max(len(tokens & set(tokenize(hits[c - 1].chunk.text))) / len(tokens) for c in nums)
        supports.append(best)
        if best < WEAK_SUPPORT:
            weak.append(s)

    citations = [
        {
            "n": c,
            "source": hits[c - 1].chunk.source,
            "page": hits[c - 1].chunk.page,
            "chunk_id": hits[c - 1].chunk.chunk_id,
            "snippet": hits[c - 1].chunk.text[:200],
        }
        for c in cited
        if 1 <= c <= n
    ]
    return {
        "citations": citations,
        "invalid": invalid,
        "coverage": covered / len(sentences) if sentences else 0.0,
        "grounding": sum(supports) / len(supports) if supports else 0.0,
        "weak": weak,
    }
