"""CLI: python -m rag.ask "question"   or   python -m rag.ask -i"""
from __future__ import annotations

import argparse

from .factory import build_pipeline
from .pipeline import MODES


def show(ans, show_context: bool) -> None:
    print("\n" + ans.text)
    if ans.abstained:
        print("\n(abstained: no sufficiently supported answer)")
    if ans.citations:
        print("\nSources:")
        for c in ans.citations:
            print(f"  [{c['n']}] {c['source']}, page {c['page']}  ({c['chunk_id']})")
    if ans.invalid_citations:
        print(f"\nWARNING invalid citation numbers: {ans.invalid_citations}")
    if ans.weak_sentences:
        print("\nWARNING weakly supported sentences:")
        for s in ans.weak_sentences:
            print("  -", s)
    if not ans.abstained:
        print(f"\ncitation coverage={ans.coverage:.0%}  grounding={ans.grounding:.2f}")
    if show_context:
        print("\n--- retrieved context ---")
        for i, h in enumerate(ans.hits, 1):
            print(f"[{i}] score={h.score:.3f} dense_rank={h.dense_rank} bm25_rank={h.bm25_rank} "
                  f"{h.chunk.source} p{h.chunk.page}\n    {h.chunk.text[:300]}...")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("-i", "--interactive", action="store_true")
    ap.add_argument("--mode", choices=MODES, default="hybrid_rerank")
    ap.add_argument("--show-context", action="store_true")
    args = ap.parse_args()
    if not args.question and not args.interactive:
        ap.error("give a question or use -i")

    pipe = build_pipeline()
    if args.question:
        show(pipe.ask(args.question, args.mode), args.show_context)
    while args.interactive:
        try:
            q = input("\nQuestion (blank to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        show(pipe.ask(q, args.mode), args.show_context)


if __name__ == "__main__":
    main()
