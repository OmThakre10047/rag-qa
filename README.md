# rag-qa

A from-scratch, dependency-light **Retrieval-Augmented Generation (RAG) question-answering system** in Python. It answers questions strictly from your own documents (PDF / TXT / MD), using hybrid retrieval (dense vectors + BM25), cross-encoder reranking, and grounded answer generation with per-sentence citations — plus built-in verification and abstention when the documents don't contain an answer.

No LangChain, no LlamaIndex, no vector database server. Just `faiss-cpu`, `rank-bm25`, `sentence-transformers`, and one LLM API (or a local Ollama model).

---

## Features

- **Hybrid retrieval** — dense embeddings (FAISS, exact inner-product search on normalized vectors, i.e. cosine similarity) fused with sparse BM25 keyword search via **Reciprocal Rank Fusion (RRF)**.
- **Cross-encoder reranking** — retrieved candidates are re-scored by a cross-encoder (`ms-marco-MiniLM-L-6-v2`) that reads query + passage together for much better precision than bi-encoders alone.
- **Grounded generation** — the LLM sees only numbered context passages and is instructed to cite `[1]`, `[2]`... after every factual sentence, and to refuse when the answer isn't in the documents.
- **Answer verification** — every generated answer is post-checked:
  - **citation coverage** — share of sentences that carry a valid citation,
  - **grounding** — mean lexical overlap between cited sentences and their sources,
  - **invalid-citation detection** — flags hallucinated citation numbers,
  - **abstention** — returns *"I could not find the answer..."* when retrieval confidence (best reranker score) falls below a threshold, or when the LLM itself declines.
- **Four retrieval modes** — `dense`, `bm25`, `hybrid`, `hybrid_rerank` — so you can measure exactly what each component adds.
- **Built-in evaluation harness** — Recall@k / MRR@k per retrieval mode, plus answer-level metrics (keyword accuracy, abstain accuracy, coverage, grounding).
- **Fully tested** — pure-logic unit tests with fake embedders/LLMs (`tests/fakes.py`), so the test suite needs no models, no network, and no API key.
- **Swappable LLM** — Anthropic Claude or a fully local/free Ollama model, selected by one env var.

---

## Architecture

The pipeline follows a clear nine-step design (`rag/` — one module per step):

```
                       ┌──────────────────────  INGEST (offline, once)  ──────────────────────┐
                       │                                                                      │
 data/raw/*.pdf,txt,md │  1. loader.py    extract clean, page-annotated text (pypdf)          │
        ─────────────► │  2. chunker.py   sentence-aligned chunks, 800 chars / 150 overlap    │
                       │  3. embedder.py  BAAI/bge-small-en-v1.5 (normalized vectors)         │
                       │  4. kb.py        FAISS IndexFlatIP (4a) + BM25Okapi (4b),            │
                       │                  saved to data/index/ (4c)                           │
                       └──────────────────────────────────────────────────────────────────────┘

                       ┌──────────────────────  QUERY (per question)  ────────────────────────┐
                       │                                                                      │
 "Who proposed the     │  5. hybrid.py      RRF fusion of dense + BM25 ranked lists           │
  transformer?"  ────► │  6. reranker.py    cross-encoder re-scores the fused candidates      │
                       │  7. llm.py         Anthropic / Ollama wrapper                        │
                       │  8. qa.py          grounded prompt → answer → citation + grounding   │
                       │                    verification, abstention                          │
                       │  9. pipeline.py    orchestrates 5 → 8                                │
                       └──────────────────────────────────────────────────────────────────────┘
```

### How retrieval fusion works

1. The query is embedded (with BGE's `"Represent this sentence for searching relevant passages: "` prefix) and the top-20 dense hits are fetched; the top-20 BM25 hits are fetched in parallel.
2. Both ranked lists are combined with **Reciprocal Rank Fusion**: `score(d) = Σ 1 / (k + rank(d))` with `k = 60`. RRF needs no score calibration between the two very different scoring scales.
3. The top-20 fused candidates are re-scored by the cross-encoder, which sees `(query, passage)` jointly, and the top-5 survive to the prompt.

### How answer verification works

Each generated answer is split into sentences. For every sentence that carries citations, the verifier computes the **maximum token-level lexical support** across the cited passages. Sentences with support below `0.30` are reported as *weakly supported*; citation numbers outside `[1..n]` are reported as *invalid*. If the best reranker score for the query is below `MIN_RERANK_SCORE`, the LLM is never called and the system abstains — a cheap, effective guard against confident nonsense.

---

## Project layout

```
rag-qa/
├── data/
│   ├── raw/                 # ← drop your documents here (.pdf, .txt, .md)
│   └── index/               # built artifacts: chunks.jsonl + dense.faiss
├── eval/
│   └── eval_Set.jsonl       # your QA evaluation set (schema below)
├── rag/
│   ├── loader.py            # 1. PDF/TXT/MD → cleaned PageText objects
│   ├── chunker.py           # 2. pages → overlapping sentence-aligned chunks
│   ├── embedder.py          # 3. sentence-transformers wrapper (lazy import)
│   ├── vector_store.py      # 4a. FAISS flat inner-product index (+save/load)
│   ├── bm25_store.py        # 4b. BM25Okapi index, tokenizer, stopwords
│   ├── kb.py                # 4c. KnowledgeBase = chunks + both indexes
│   ├── hybrid.py            # 5. reciprocal rank fusion
│   ├── reranker.py          # 6. cross-encoder reranker
│   ├── llm.py               # 7. AnthropicLLM / OllamaLLM behind one Protocol
│   ├── qa.py                # 8. prompting, citation extraction, verification
│   ├── pipeline.py          # 9. RAGPipeline: retrieve() + ask()
│   ├── evaluate.py          # CLI: retrieval + answer metrics
│   ├── factory.py           # builds a ready-to-use pipeline from the index
│   ├── config.py            # all tunables, env-overridable, in one dataclass
│   ├── ingest.py            # CLI: build the index
│   └── ask.py               # CLI: one-shot / interactive questioning
├── tests/                   # pytest suite (models faked — runs in seconds)
├── download_models.py       # pre-warms the embedding + reranker model caches
├── conftest.py
├── .env.example
└── requirements.txt
```

---

## Getting started

### 1. Install

Requires **Python 3.10+** (the code uses `int | None` syntax).

```bash
git clone https://github.com/OmThakre10047/rag-qa.git
cd rag-qa
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
```

Then edit `.env`. The only mandatory setting is an API key **if** you use the Anthropic provider:

```ini
ANTHROPIC_API_KEY=sk-ant-...
```

To run **100% locally and free**, switch to Ollama instead:

```ini
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.1:8b
# OLLAMA_HOST=http://localhost:11434   # default
```

(With Ollama you need `ollama serve` running and `ollama pull llama3.1:8b` done once.)

### 3. Add documents

Drop your files into `data/raw/`:

```
data/raw/
├── rag_lewis.pdf
├── attention.pdf
└── notes.md
```

### 4. (Optional) Pre-download the models

Embedding and reranker models are pulled from Hugging Face on first use. To do it up front (e.g. while offline later):

```bash
python download_models.py
```

### 5. Build the index

```bash
python -m rag.ingest
```

```
Loaded 22 pages from 4 files
Created 41 chunks (avg 743 chars)
Saved index to data/index in 9.8s
```

Re-run this whenever `data/raw/` changes. Useful flags: `--data-dir`, `--index-dir`, `--chunk-size`, `--overlap`.

---

## Usage

### Ask a question (one-shot)

```bash
python -m rag.ask "What is retrieval-augmented generation?"
```

```
Retrieval-augmented generation (RAG) combines a pre-trained
parametric memory with a non-parametric retrieval over a
Wikipedia corpus [1]. ...

Sources:
  [1] rag_lewis.pdf, page 1  (rag_lewis-p1-c0)

citation coverage=100%  grounding=0.61
```

### Interactive session

```bash
python -m rag.ask -i
```

### Inspect what was retrieved

```bash
python -m rag.ask "..." --show-context
```

Prints each retrieved chunk with its fused score, dense/BM25 ranks, source, and page — handy for debugging retrieval quality.

### Choose a retrieval mode

```bash
python -m rag.ask "..." --mode dense
python -m rag.ask "..." --mode bm25
python -m rag.ask "..." --mode hybrid
python -m rag.ask "..." --mode hybrid_rerank   # default; needs the reranker
```

### Run the evaluation harness

```bash
# Retrieval metrics only (fast, no LLM calls):
python -m rag.evaluate --eval-file eval/eval_Set.jsonl

# Also grade generated answers (calls the LLM):
python -m rag.evaluate --eval-file eval/eval_Set.jsonl --with-llm
```

Sample output:

```
mode                n    recall@5    mrr@5
dense               12       0.917   0.783
bm25                12       0.833   0.650
hybrid              12       0.917   0.833
hybrid_rerank       12       0.917   0.875
```

---

## Evaluation set format

`eval/eval_Set.jsonl` is one JSON object per line:

```jsonc
{
  "question": "Who proposed the transformer architecture?",
  "answerable": true,
  "gold": "Vaswani et al.",            // substring that must appear in a relevant chunk
  "answer_keywords": ["vaswani"]        // optional: all must appear in a correct answer
}
```

For questions the documents **cannot** answer, set `"answerable": false` and omit `gold` — these test abstention.

### Metrics explained

| Metric | What it measures |
|---|---|
| `recall@k` / `mrr@k` | Of the answerable questions, in how many does a chunk containing the `gold` phrase appear in the top-k (and how high)? Reported per retrieval mode, so you can quantify the contribution of BM25, RRF, and reranking. |
| `keyword_accuracy` | Generated answers that contain all `answer_keywords`. |
| `abstain_accuracy` | Unanswerable questions correctly met with abstention. |
| `mean_citation_coverage` | Share of answer sentences carrying a valid citation. |
| `mean_grounding` | Mean lexical support of cited sentences against their sources. |
| `answers_with_invalid_citations` | Count of answers citing passage numbers that don't exist. |

---

## Configuration

Every tunable lives in [`rag/config.py`](rag/config.py) and can be overridden via environment variables / `.env`:

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Required when `LLM_PROVIDER=anthropic`. |
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `ollama`. |
| `LLM_MODEL` | `claude-sonnet-5-5` | Anthropic model name. |
| `OLLAMA_MODEL` | `llama3.1:8b` | Ollama model tag. |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL. |
| `MAX_ANSWER_TOKENS` | `700` | Max tokens for a generated answer. |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Bi-encoder for dense retrieval. |
| `QUERY_PREFIX` | `Represent this sentence for ...` | BGE query-side instruction prefix. |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranker. |
| `CHUNK_SIZE` | `800` | Max chunk length (characters). |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive chunks (`< CHUNK_SIZE`). |
| `TOP_K_DENSE` | `20` | Dense candidates fetched before fusion. |
| `TOP_K_BM25` | `20` | BM25 candidates fetched before fusion. |
| `TOP_K_FUSED` | `20` | Candidates kept after RRF. |
| `TOP_K_FINAL` | `5` | Chunks passed to the LLM. |
| `RRF_K` | `60` | RRF smoothing constant. |
| `MIN_RERANK_SCORE` | *(unset)* | Abstain if the best reranker score is below this. Try `0.0` to start tuning. |

---

## Testing

The test suite fakes the embedder, reranker, LLM, and index (`tests/fakes.py`), so it exercises all pipeline logic with zero model downloads and no API key:

```bash
pytest -v
```

Covers: text cleaning & PDF handling, chunking (overlap, edge cases), RRF, KB save/load round-trip, retrieval modes, citation extraction/verification, and the full ask/abstain flow.

---

## Design notes

- **Why exact FAISS search?** `IndexFlatIP` over normalized vectors is exact cosine similarity. For corpus sizes where a flat index is feasible (up to a few hundred thousand chunks), approximate indexes (IVF/HNSW) add complexity without practical benefit.
- **BM25 is rebuilt at load time, not persisted** — it is cheap to construct and guarantees the lexical index always matches `chunks.jsonl`.
- **Query prefix matters.** BGE models are trained with an instruction prefix on the *query* side only; documents are embedded without it. `Embedder.encode_query` applies it, `encode_documents` doesn't.
- **Abstention is layered**: threshold-based abstention (`MIN_RERANK_SCORE`) before calling the LLM, prompt-enforced refusal (`NOT_FOUND`) inside the LLM, and post-hoc verification of every generated answer.
- **Everything is a pure function of the saved index** — `build_pipeline()` (in `factory.py`) reconstructs the full stack from `data/index/`, which keeps the CLIs and the tests symmetric.

## License

MIT
