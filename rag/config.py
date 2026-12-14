"""Central configuration. Every tunable number lives here."""
from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
def _opt_float(name: str) -> Optional[float]:
 raw = os.getenv(name)
 return float(raw) if raw not in (None, "") else None
@dataclass(frozen=True)
class Settings:
 # --- paths ---
 raw_dir: Path = ROOT / "data" / "raw"
 index_dir: Path = ROOT / "data" / "index"
 # --- models ---
 embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
 query_prefix: str = os.getenv(
 "QUERY_PREFIX", "Represent this sentence for searching relevant passages: "
 )
 rerank_model: str = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
 llm_provider: str = os.getenv("LLM_PROVIDER", "anthropic") # anthropic | ollama
 llm_model: str = os.getenv("LLM_MODEL", "claude-sonnet-5-5")
 ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
 ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
 max_answer_tokens: int = int(os.getenv("MAX_ANSWER_TOKENS", "700"))
 # --- chunking (characters) ---
 chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
 chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
 # --- retrieval ---
 top_k_dense: int = int(os.getenv("TOP_K_DENSE", "20"))
 top_k_bm25: int = int(os.getenv("TOP_K_BM25", "20"))
 top_k_fused: int = int(os.getenv("TOP_K_FUSED", "20"))
 top_k_final: int = int(os.getenv("TOP_K_FINAL", "5"))
 rrf_k: int = int(os.getenv("RRF_K", "60"))
 # --- answer safety ---
 # If the best reranker score is below this, skip the LLM and abstain. None = disabled.
 min_rerank_score: Optional[float] = _opt_float("MIN_RERANK_SCORE")
settings = Settings()
