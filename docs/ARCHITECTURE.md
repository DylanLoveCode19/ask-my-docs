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
  api/             # main.py (FastAPI), schemas.py, demo.py (GET / demo UI)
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
- **Grounded generation & citation enforcement (M4):** `OpenAILLMClient` implements the
  `LLMClient` protocol against any OpenAI-compatible endpoint via `.env` (`LLM_BASE_URL`,
  `LLM_API_KEY`, `LLM_MODEL`) with JSON mode and configurable transport retries
  (`generation.api_max_retries`). `GroundedGenerator` enforces a pre-generation rerank
  confidence gate (`generation.min_rerank_score=2.0`), parses and validates every returned
  citation (`chunk_id` in retrieved context, authoritative `Chunk.doc` mapping, and
  verbatim/near-verbatim substring match via `quote_matches_chunk` with minimum length
  `min_quote_chars=12` and `quote_match_threshold=0.90`), performs up to `max_retries=1`
  corrective retries on failure, and otherwise refuses cleanly. `api/main.py` exposes
  `GET /` (zero-dependency HTML demo page from `api/demo.py`, excluded from OpenAPI),
  `POST /ask`, and `GET /health` via `create_app(service=...)` with lazy lifespan
  initialization so importing the module or running offline `TestClient` tests needs no
  external services.
- **Observability & tracing (M5):** `Tracer` / `SpanHandle` protocols in
  `obs/tracing.py` isolate Langfuse from retrieval, generation, API, and test code.
  `build_tracer(settings)` returns `NoopTracer` (ContextVar-backed 32-hex `trace_id`,
  zero network) when Langfuse credentials are unset or `observability.enabled=false`,
  and `LangfuseTracer` (OpenTelemetry-native Langfuse v5) when configured via
  `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` / `LANGFUSE_HOST`.
  `AskService.ask` starts a root `ask` trace in a fresh OpenTelemetry root context (so
  FastAPI's internal HTTP telemetry span never creates a dangling parent), propagates
  `contextvars.copy_context()` into `ThreadPoolExecutor` workers so parallel
  `retrieve_bm25` and `retrieve_dense` spans stay nested under `ask`, and records
  `fuse`, `rerank`, `generate` (model, `usage_details`, `cost_details`), and
  `validate_citations` spans, returning the real Langfuse `trace_id` in `AskResponse`.
  `obs/logging.py` emits one structured JSON `ask_request` log line per request with
  per-stage latencies, tokens, and computed USD cost. `evals/metrics.py` aggregates
  p50/p95 latencies across all 6 stages plus cost percentiles, and `--mode generation --trace`
  attaches deterministic `citation_valid` / `refusal_correct` scores to traces.
- **Local models = near-zero marginal cost.** Only the generator and the Ragas judge call an API.
- **Provider-agnostic LLM:** one `LLMClient` protocol; base URL, key and model come from env.
- **Cost accounting:** price per 1M input/output tokens in `config/app.yaml`;
  `obs/cost.py` computes USD per request from reported usage.
- **Eval & CI gating (M6):** `evals/report.py` loads `config/thresholds.yaml` (read-only)
  and `reports/baseline.json`, evaluates absolute thresholds plus `max_metric_drop_vs_baseline`
  regression checks, and writes `reports/eval_<sha>.json` and `reports/eval_<sha>.md`.
  `evals/ragas_runner.py` wraps Ragas v0.4 (`Faithfulness`, `AnswerRelevancy`, `ContextPrecision`)
  behind a swappable `RagasScorer` protocol using `ragas.llms.llm_factory` + `openai.AsyncOpenAI`
  for the configured judge and a local `FastEmbedder` adapter (`BaseRagasEmbedding`) for zero-cost
  relevancy embeddings, backed by an atomic JSON disk cache (`data/eval/.cache/`) keyed by
  `(question, config_hash)` and a configurable `eval.ragas_max_samples` cap. GitHub Actions runs
  `make eval-fast` (with a Qdrant service container and cached ONNX models) on every PR in
  `.github/workflows/ci.yml`, and runs `make eval-full` nightly or on the `full-eval` PR label in
  `.github/workflows/eval-full.yml`.
- **Eval cost control:** `eval-fast` never calls an LLM. `eval-full` caches LLM and judge
  outputs on disk keyed by (question, config hash).
- **Baseline file:** `reports/baseline.json` is committed in M6; CI compares
  against thresholds and also reports delta vs baseline.
