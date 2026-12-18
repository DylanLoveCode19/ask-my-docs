# ARCHITECTURE

## Request flow
```
question
  -> embed query (bge-small, local)
  -> [parallel] BM25 top-N (bm25s)  +  dense top-N (Qdrant)
  -> RRF fusion (own implementation, k=60) -> top-M candidates
  -> cross-encoder rerank (bge-reranker-base, local) -> top-K
  -> confidence gate (rerank score threshold) -> refuse if too low
  -> generate (OpenAI-compatible LLM, JSON output with citations)
  -> validate citations (ids exist, quotes are substrings) -> retry once -> refuse
  -> response + Langfuse trace
```

## Layout
```
src/askdocs/
  config.py        # pydantic-settings; loads .env + config/*.yaml
  ingest/          # loaders.py, chunking.py, indexer.py
  retrieval/       # bm25.py, dense.py, fusion.py (RRF), rerank.py, pipeline.py
  generation/      # prompts.py, llm.py, citations.py
  obs/             # tracing.py (Langfuse wrapper), cost.py (token -> USD from config)
  api/             # main.py (FastAPI), schemas.py
  evals/           # run_eval.py, metrics.py, ragas_runner.py, report.py
config/            # app.yaml (models, k values, chunk size, prices), thresholds.yaml
data/corpus/       # pinned docs + SOURCES.md
data/eval/         # golden.jsonl (human-owned, do not edit via agent)
tests/             # unit tests with fakes for LLM and embedder
reports/           # eval outputs (gitignored except baseline.json)
```

## Key design decisions
- **M0 configuration:** `Settings` validates `config/app.yaml`, with `.env` and
  environment overrides (nested keys use `__`). Run from the repository root.
  Credentials may be empty for offline checks; service clients and threshold
  loading are deferred to the milestones that use them. See `DEVELOPMENT.md`.
- **Chunking:** split markdown by headings first (preserving CommonMark code fences
  and stripping YAML frontmatter and trailing heading anchors from `heading_path`),
  then by token budget with exact token overlap using an offline regex span tokenizer.
  Each chunk keeps `doc`, `source`, `heading_path`, verbatim `text` (`content[start_char:end_char]`),
  `start_char`, `end_char`, `token_count`, and `chunk_id` (16-char SHA-256 prefix of `doc:start_char`).
- **Indexing (M1):** dense vectors (`BAAI/bge-small-en-v1.5` via `fastembed` behind an
  `Embedder` protocol) and sparse BM25 (`bm25s`, saved with chunk payloads under
  `data/index/bm25/`) index `heading_path + text` while storing verbatim `text` for
  citation checks. Qdrant point IDs map deterministically via `uuid5(NAMESPACE_URL, chunk_id)`
  while keeping the short `chunk_id` in the payload. `data/index/manifest.json` records
  corpus/chunk counts and indexing config.
- **Why RRF:** needs no score normalisation between BM25 and cosine. ~20 lines, unit-tested.
- **Hybrid retrieval (M2):** `BM25Retriever` loads `data/index/bm25/` and filters out
  zero-score (`<= 0.0`) padded hits before fusion so non-matching chunks do not receive
  RRF votes. `DenseRetriever` embeds queries via `Embedder.embed_query` and queries Qdrant
  with `query_points`. `RetrievalPipeline` runs BM25 and dense concurrently via
  `ThreadPoolExecutor`, fuses with RRF (`k=60`, deterministic tie-breaking by
  `(-score, best_rank, chunk_id)`), and records per-stage latencies (`bm25_ms`, `dense_ms`,
  `fuse_ms`, `rerank_ms`, `total_ms`). `eval-fast` computes `hit@k`, chunk-rank `MRR@k`,
  and per-stage latency aggregates over answerable golden items with zero LLM calls.
- **Cross-encoder reranking (M3):** `Reranker` protocol abstracts reranking so tests swap
  in deterministic fakes offline. `FastEmbedReranker` wraps `fastembed`'s ONNX
  `TextCrossEncoder` (`BAAI/bge-reranker-base`, configured in `config/app.yaml` with
  `retrieval.rerank_batch_size=32`), scoring `chunk.index_text()` (`heading_path + text`)
  over the top `fusion_top_m` RRF candidates while preserving verbatim `chunk.text` for
  M4 citation checks. Raw cross-encoder logits are stored on `RetrievedChunk.score`
  (`source_stage="rerank"`) with deterministic tie-breaking preserving upstream RRF order.
- **Local models = near-zero marginal cost.** Only the generator and the Ragas judge call an API.
- **Provider-agnostic LLM:** one `LLMClient` protocol; base URL, key and model come from env.
- **Cost accounting:** price per 1M input/output tokens in `config/app.yaml`;
  `obs/cost.py` computes USD per request from reported usage.
- **Tracing:** wrapper around Langfuse so tests can swap in a no-op tracer.
- **Eval cost control:** `eval-fast` never calls an LLM. `eval-full` caches LLM and judge
  outputs on disk keyed by (question, config hash).
- **Baseline file:** `reports/baseline.json` is committed after M6; CI compares
  against thresholds and also reports delta vs baseline.
