"""Step 4b: keyword (lexical) search with BM25."""
from __future__ import annotations
import re
import numpy as np
from rank_bm25 import BM25Okapi
STOPWORDS = {
 "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are",
 "was", "were", "be", "by", "as", "at", "it", "its", "this", "that", "from", "which",
 "what", "how", "why", "do", "does", "did", "can", "we", "our", "their", "than", "then",
}
_TOKEN = re.compile(r"[a-z0-9]+")
def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]
class BM25Index:
    def __init__(self, texts: list[str]):
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.n = len(texts)
    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        tokens = tokenize(query)
        if not tokens or self.n == 0:
            return []
        scores = self.bm25.get_scores(tokens)
        order = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]