"""CLI: python -m rag.ingest  -> load, chunk, embed, index, save."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .chunker import chunk_pages
from .config import settings
from .embedder import Embedder
from .kb import KnowledgeBase
from .loader import load_directory


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the search index from data/raw.")
    ap.add_argument("--data-dir", type=Path, default=settings.raw_dir)
    ap.add_argument("--index-dir", type=Path, default=settings.index_dir)
    ap.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    ap.add_argument("--overlap", type=int, default=settings.chunk_overlap)
    args = ap.parse_args()

    t0 = time.time()
    pages = load_directory(args.data_dir)
    if not pages:
        sys.exit(f"No .pdf/.txt/.md text found in {args.data_dir}")
    print(f"Loaded {len(pages)} pages from {len({p.source for p in pages})} files")

    chunks = chunk_pages(pages, args.chunk_size, args.overlap)
    avg = sum(len(c.text) for c in chunks) / len(chunks)
    print(f"Created {len(chunks)} chunks (avg {avg:.0f} chars)")

    embedder = Embedder(settings.embed_model, settings.query_prefix)
    kb = KnowledgeBase.build(chunks, embedder)
    kb.save(args.index_dir)
    print(f"Saved index to {args.index_dir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
