"""CLI: python -m rag.evaluate --eval-file eval/eval_set.jsonl [--with-llm]"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .pipeline import MODES


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def is_relevant(chunk_text: str, gold: str) -> bool:
    return normalize(gold) in normalize(chunk_text)


def load_items(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_retrieval(pipe, items: list[dict], mode: str, k: int = 5) -> dict:
    """Recall@k and MRR@k. A chunk is relevant if it contains the item's `gold` phrase."""
    hits_at_k, rr_sum, n = 0, 0.0, 0
    for it in items:
        if not it.get("answerable", True) or not it.get("gold"):
            continue
        n += 1
        for rank, h in enumerate(pipe.retrieve(it["question"], mode, top_k=k), start=1):
            if is_relevant(h.chunk.text, it["gold"]):
                hits_at_k += 1
                rr_sum += 1.0 / rank
                break
    return {"mode": mode, "n": n, f"recall@{k}": hits_at_k / n if n else 0.0,
            f"mrr@{k}": rr_sum / n if n else 0.0}


def evaluate_answers(pipe, items: list[dict], mode: str = "hybrid_rerank") -> dict:
    kw_ok = kw_n = abst_ok = abst_n = invalid = grounding_n = 0
    coverage = grounding = 0.0
    for it in items:
        ans = pipe.ask(it["question"], mode)
        if it.get("answerable", True):
            kws = [k.lower() for k in it.get("answer_keywords", [])]
            if kws:
                kw_n += 1
                kw_ok += all(k in ans.text.lower() for k in kws)
            if not ans.abstained:
                coverage += ans.coverage
                grounding += ans.grounding
                grounding_n += 1
                invalid += bool(ans.invalid_citations)
        else:
            abst_n += 1
            abst_ok += ans.abstained
    g = max(grounding_n, 1)
    return {
        "keyword_accuracy": kw_ok / kw_n if kw_n else None,
        "abstain_accuracy": abst_ok / abst_n if abst_n else None,
        "mean_citation_coverage": coverage / g,
        "mean_grounding": grounding / g,
        "answers_with_invalid_citations": invalid,
    }


def main() -> None:
    from .factory import build_pipeline

    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-file", default="eval/eval_set.jsonl")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--with-llm", action="store_true", help="also grade generated answers")
    args = ap.parse_args()

    items = load_items(args.eval_file)
    pipe = build_pipeline(with_llm=args.with_llm)

    print(f"\n{'mode':<15}{'n':>4}{'recall@'+str(args.k):>12}{'mrr@'+str(args.k):>10}")
    for mode in MODES:
        r = evaluate_retrieval(pipe, items, mode, args.k)
        print(f"{mode:<15}{r['n']:>4}{r[f'recall@{args.k}']:>12.3f}{r[f'mrr@{args.k}']:>10.3f}")

    if args.with_llm:
        print("\nAnswer-level metrics (hybrid_rerank):")
        for k, v in evaluate_answers(pipe, items).items():
            print(f"  {k}: {v if v is None or isinstance(v, int) else round(v, 3)}")


if __name__ == "__main__":
    main()
