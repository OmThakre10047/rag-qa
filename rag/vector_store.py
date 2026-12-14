"""Step 4a: exact vector search with FAISS"""
from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np

class DenseIndex:
    def __init__(self, dim: int, index: faiss.index | None = None):
        self.dim = dim
        self.index = index if index is not None else faiss.IndexFlatIP(dim)

    def add(self, vectors: np.ndarray) -> None:
        assert vectors.ndim == 2 and vectors.shape[1] == self.dim
        self.index.add(np.ascontiguousarray(vectors, dtype="float32"))

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        k = min(k, self.index.ntotal)
        if k == 0:
            return []
        scores, ids = self.index.search(np.ascontiguousarray(query_vec, dtype="float32"), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]
    
    def save(self, path: str | Path) -> None:
        faiss.write_index(self.index, str(path))
    
    @classmethod
    def load(cls, path: str | Path) -> "DenseIndex":
        index = faiss.read_index(str(path))
        return cls(index.d, index)