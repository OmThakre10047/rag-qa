"""Builds a ready-to-use pipeline from the saved index (used by the CLIs)."""
from __future__ import annotations
from .config import Settings, settings as default_settings
from .embedder import Embedder
from .kb import KnowledgeBase
from .llm import get_llm
from .pipeline import RAGPipeline
from .reranker import Reranker
def build_pipeline(s: Settings = default_settings, with_reranker=True, with_llm=True) -> RAGPipeline:
    kb = KnowledgeBase.load(s.index_dir)
    embedder = Embedder(s.embed_model, s.query_prefix)
    reranker = Reranker(s.rerank_model) if with_reranker else None
    llm = get_llm(s) if with_llm else None
    return RAGPipeline(kb, embedder, reranker, llm, s)