"""Step 5: Reciprocal Rank Fusion of several ranked lists."""
from __future__ import annotations
def reciprocal_rank_fusion(
    rankings: list[list[int]], k: int = 60, top_n: int | None = None
) -> list[tuple[int, float]]:
    """score(d) = sum over lists of 1 / (k + rank_of_d), ranks start at 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return fused[:top_n] if top_n else fused
