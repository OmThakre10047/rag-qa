"""Step 4c: the knowledge base = chunks + dense index + BM25 index, with save/load."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .bm25_store import BM25Index
from .chunker import Chunk
from .vector_store import DenseIndex
class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], dense: DenseIndex, bm25: BM25Index):
        self.chunks, self.dense, self.bm25 = chunks, dense, bm25
    @classmethod
    def build(cls, chunks: list[Chunk], embedder) -> "KnowledgeBase":
        if not chunks:
            raise ValueError("No chunks to index.")
        texts = [c.text for c in chunks]
        vectors = embedder.encode_documents(texts)
        dense = DenseIndex(vectors.shape[1])
        dense.add(vectors)
        return cls(chunks, dense, BM25Index(texts))
    def search_dense(self, query_vec: np.ndarray, k: int):
        return self.dense.search(query_vec, k)
    def search_bm25(self, query: str, k: int):
        return self.bm25.search(query, k)
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        self.dense.save(d / "dense.faiss")
    @classmethod
    def load(cls, directory: str | Path) -> "KnowledgeBase":
        d = Path(directory)
        with open(d / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]
        dense = DenseIndex.load(d / "dense.faiss")
        return cls(chunks, dense, BM25Index([c.text for c in chunks])) # BM25 is cheap to rebuild