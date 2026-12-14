"""Step 3: dense embeddings with sentence-transformers (lazy import keeps tests fast)."""
from __future__ import annotations

import numpy as np

class Embedder:
    def __init__(self, model_name: str, query_prefix: str = ""):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.query_prefix = query_prefix
        self.dim = int(self.model.get_embedding_dimension())

    def encode_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 64,
            convert_to_numpy=True,
        )
        return vecs.astype("float32")

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_documents([self.query_prefix + query])
    