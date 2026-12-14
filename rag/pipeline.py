"""Step 9: the RAG pipeline = retrieve (dense + BM25 -> RRF -> rerank) then generate."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .chunker import Chunk
from .config import Settings, settings as default_settings
from .hybrid import reciprocal_rank_fusion
from .qa import NOT_FOUND, SYSTEM_PROMPT, Answer, build_user_prompt, verify_answer

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None


class RAGPipeline:
    def __init__(self, kb, embedder, reranker=None, llm=None, settings: Settings = default_settings):
        self.kb, self.embedder, self.reranker, self.llm, self.settings = (
            kb, embedder, reranker, llm, settings,
        )

    def retrieve(
        self, query: str, mode: str = "hybrid_rerank", top_k: Optional[int] = None
    ) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        s = self.settings
        top_k = top_k or s.top_k_final

        dense, sparse = [], []
        if mode != "bm25":
            dense = self.kb.search_dense(self.embedder.encode_query(query), s.top_k_dense)
        if mode != "dense":
            sparse = self.kb.search_bm25(query, s.top_k_bm25)
        d_rank = {i: r for r, (i, _) in enumerate(dense, start=1)}
        b_rank = {i: r for r, (i, _) in enumerate(sparse, start=1)}

        if mode == "dense":
            ordered = dense
        elif mode == "bm25":
            ordered = sparse
        else:
            ordered = reciprocal_rank_fusion(
                [[i for i, _ in dense], [i for i, _ in sparse]], k=s.rrf_k, top_n=s.top_k_fused
            )

        if mode == "hybrid_rerank":
            if self.reranker is None:
                raise ValueError("hybrid_rerank needs a reranker")
            ids = [i for i, _ in ordered]
            scores = self.reranker.score(query, [self.kb.chunks[i].text for i in ids])
            ordered = sorted(zip(ids, scores), key=lambda t: -t[1])

        return [
            Hit(self.kb.chunks[i], float(sc), d_rank.get(i), b_rank.get(i))
            for i, sc in ordered[:top_k]
        ]

    def ask(self, question: str, mode: str = "hybrid_rerank") -> Answer:
        hits = self.retrieve(question, mode)
        threshold = self.settings.min_rerank_score
        weak_evidence = (
            mode == "hybrid_rerank" and threshold is not None and hits and hits[0].score < threshold
        )
        if not hits or weak_evidence:
            return Answer(question, NOT_FOUND, abstained=True, hits=hits)
        if self.llm is None:
            raise RuntimeError("No LLM configured for ask().")

        raw = self.llm.generate(SYSTEM_PROMPT, build_user_prompt(question, hits))
        if NOT_FOUND.lower() in raw.lower():
            return Answer(question, NOT_FOUND, abstained=True, hits=hits)
        v = verify_answer(raw, hits)
        return Answer(
            question, raw, v["citations"], v["invalid"], v["coverage"], v["grounding"],
            v["weak"], False, hits,
        )
