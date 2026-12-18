# PLAN

Rules: one milestone per session. Write tests/eval checks first. Tick the box when
all acceptance checks pass. Do not start the next milestone without being asked.

## M0 Scaffold
- [x] `pyproject.toml` (uv), package skeleton per ARCHITECTURE.md, `Makefile`, ruff + mypy config
- [x] `docker-compose.yml` with Qdrant, `.env.example`, `config/app.yaml`, `config/thresholds.yaml`
- [x] GitHub Actions workflow: lint + unit tests on PR
- Acceptance: `make setup && make lint && make test` pass on a clean clone; CI is green

**M0 acceptance complete (2026-10-01).** `make setup`, `make lint`, `make test`,
and `docker compose config --quiet` passed locally and on an actual clean Git
clone with a new Python 3.12 virtualenv. Ruff passed, mypy passed for 27 source
files, and all 9 offline tests passed.

Branch: `verify/m0-pr-ci`; [PR #1](https://github.com/DylanLoveCode19/ask-my-docs/pull/1)
targets `main`. The [PR CI run](https://github.com/DylanLoveCode19/ask-my-docs/actions/runs/36874000510)
passed all steps, including Docker Compose validation, at verification commit
`3d06db115779ee170b509ed2c3b6f895bcef09f3`. See `docs/DEVELOPMENT.md` for setup
and dependency rationale. M0 has no remaining acceptance blockers. M1 remains
pending and requires a separate request.

## M1 Ingestion
- [x] Download/sync script for pinned Langfuse + Ragas docs; writes `data/corpus/SOURCES.md`
- [x] Heading-aware chunker with stable chunk ids
- [x] Indexer: dense vectors into Qdrant, BM25 index saved to disk
- Acceptance: unit tests for chunker (sizes, overlap, stable ids); `make ingest` reports file/chunk counts

**M1 acceptance complete (2026-12-18).** Implemented pinned corpus sync/loaders,
heading-aware chunking with exact token overlap and stable IDs, and dual Qdrant +
BM25s indexing on branch `feat/m1-ingestion`. `make lint` (ruff + strict mypy across
28 source files) and `make test` (27 offline unit tests, including real-corpus
invariants) passed. Live `make up && make ingest` indexed 132 files (58 Langfuse,
74 Ragas) into 1,234 chunks (tokens min=7, median=174, max=512) with 384-dim
`BAAI/bge-small-en-v1.5` vectors in Qdrant (`askdocs_chunks`) and `bm25s` persisted
to `data/index/bm25/`. `uv run python -m askdocs.ingest --sync-only` reproduced all
132 pinned documents cleanly. M2 remains pending and requires a separate request.

## M2 Hybrid retrieval
- [x] BM25 retriever, dense retriever, RRF fusion with tests (known rankings -> known fused order)
- [x] `eval-fast` v0: hit@k and MRR on golden set for bm25-only, dense-only, hybrid
- Acceptance: hybrid >= max(bm25, dense) on hit@5, or explain why not

**M2 acceptance complete (2026-12-18).** Implemented `BM25Retriever`, `DenseRetriever`,
`reciprocal_rank_fusion`, parallel `RetrievalPipeline`, deterministic metrics (`hit@k`,
`MRR@k`), and `eval-fast` v0 on branch `feat/m2-hybrid-retrieval`. `make lint` (ruff +
strict mypy across 28 files) and `make test` (42 offline unit tests) passed.

Live `make eval-fast` on the 30 answerable questions in `data/eval/golden.jsonl` (k=5,
zero LLM calls):

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Mean ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.733 | 0.900 | 1.000 | 0.834 | 0.3 | 0.7 |
| `dense` | 0.867 | 0.967 | 0.967 | 0.917 | 6.8 | 7.5 |
| `hybrid` | 0.900 | 0.967 | 0.967 | 0.933 | 7.1 | 7.9 |

**Why `hybrid` Hit@5 (0.967, 29/30) trails `bm25` (1.000, 30/30) by 1 question (`q023`):**
`hybrid` outperforms both `bm25` and `dense` on Hit@1 (`0.900` vs `0.867` / `0.733`) and
MRR@5 (`0.933` vs `0.917` / `0.834`), and comfortably clears the initial thresholds
(`hit@5 >= 0.80`, `MRR >= 0.60`). The sole miss at k=5 is `q023` (*"How does the
SemanticSimilarity metric evaluate a response in Ragas without requiring an LLM judge?"*):
BM25 matches the exact camelCase symbol `SemanticSimilarity` at rank #3, whereas the
bi-encoder dense model is pulled toward `"LLM judge"` (insensitive to the negation
`"without requiring"`) and omits `semantic_similarity.md` from its top-20. In RRF, five
dual-retrieved `"LLM as a Judge"` / `"Non LLM String Similarity"` chunks outrank the
BM25-only #3 hit, placing `semantic_similarity.md` at **rank #8**—still inside
`fusion_top_m=20` for M3's cross-encoder reranker to promote into top-5. M3 remains
pending and requires a separate request.

## M3 Rerank
- [x] Cross-encoder reranker behind an interface (fake in tests)
- [x] Add rerank stage to `eval-fast`; report before/after table
- Acceptance: results table in `docs/RESULTS.md` (bm25, dense, hybrid, hybrid+rerank), including per-stage latency

**M3 acceptance complete (2026-12-18).** Implemented `Reranker` protocol, `rerank_by_scores`,
and `FastEmbedReranker` (`BAAI/bge-reranker-base` ONNX via existing `fastembed` dependency,
zero new packages), integrated `"hybrid+rerank"` with `rerank_ms` into `RetrievalPipeline`,
extended `eval-fast` with per-stage latencies and before/after delta reporting, and published
`docs/RESULTS.md` on branch `feat/m3-rerank`. `make lint` (ruff + strict mypy across 28
files) and `make test` (50 offline unit tests using fake embedder and fake reranker) passed.

Live `make eval-fast` on the 30 answerable questions in `data/eval/golden.jsonl` (k=5,
zero LLM calls; full breakdown and analysis in `docs/RESULTS.md`):

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@5 | BM25 ms | Dense ms | Fuse ms | Rerank ms | Total ms | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.733 | 0.900 | 1.000 | 0.834 | 0.1 | 0.0 | 0.00 | 0.0 | 0.1 | 0.1 | 0.2 |
| `dense` | 0.867 | 0.967 | 0.967 | 0.917 | 0.0 | 7.9 | 0.00 | 0.0 | 7.9 | 6.6 | 13.1 |
| `hybrid` | 0.900 | 0.967 | 0.967 | 0.933 | 0.4 | 7.3 | 0.07 | 0.0 | 7.9 | 7.7 | 9.9 |
| `hybrid+rerank` | 0.867 | 1.000 | 1.000 | 0.922 | 0.7 | 36.3 | 0.08 | 2121.9 | 2163.7 | 2122.2 | 2655.6 |

Cross-encoder reranking promoted `q023` (`semantic_similarity.md`) from RRF rank #8 to #3,
lifting both `Hit@3` and `Hit@5` to **1.000 (30/30)** with zero misses at k=5. M4 remains
pending and requires a separate request.

## M4 Generation + citation enforcement
- [x] Prompt that outputs JSON `{answer, citations[]}` using only provided chunk ids
- [x] Citation validator + one corrective retry + refusal path + confidence gate
- [x] `POST /ask` and `GET /health`
- Acceptance: tests with a fake LLM cover valid, invalid id, fake quote, and no-context cases; citation validity = 1.00 on golden set; refusal accuracy reported

**M4 acceptance complete (2026-12-18).** Added `openai` (runtime) and `httpx` (dev)
dependencies, `GenerationConfig`, `obs/cost.py` (`compute_cost_usd`), provider-agnostic
`LLMClient` / `OpenAILLMClient`, grounded JSON prompts, citation validator (`quote_matches_chunk`
+ `validate_generation` + confidence gate + 1 corrective retry + refusal fallback in
`GroundedGenerator`), FastAPI `POST /ask` and `GET /health` routes, and `--mode generation`
evaluation on branch `feat/m4-generation-citations`. `make lint` (ruff + strict mypy across
28 files) and `make test` (67 offline unit tests covering valid, invalid id, fake quote,
missing citations, no-context/low-confidence, explicit LLM refusal, and FastAPI endpoints)
passed.

Live 40-question golden-set run (`uv run python -m askdocs.evals.run_eval --mode generation`
against `LLM_MODEL=gemini-3.5-flash-lite`; full details in `docs/RESULTS.md`):
- **Citation validity rate:** `1.000` (28/28 non-refused answers independently verified; 2 corrective retries recovered)
- **Refusal accuracy (unanswerable):** `1.000` (10/10 refused: 9 at the `min_rerank_score=2.0` confidence gate with 0 LLM tokens, 1 via `llm_refused`)
- **Answerable answered rate:** `0.933` (28/30; 2 conservative `llm_refused` on `q001`, `q030`)
- **Latency (mean / p50 / p95):** `4290.2 ms` / `3698.4 ms` / `8481.6 ms`

Live HTTP smoke check (`GET /health` -> 200 `ok`; `POST /ask` answerable -> 200 cited;
`POST /ask` unanswerable -> 200 `refused: true`, 0 tokens) also passed. M5 remains pending
and requires a separate request.

## M5 Observability
- [x] Langfuse tracing with spans per stage, token usage, cost, trace_id in response
- [x] Per-request latency and cost logged; p50/p95 computed in eval run
- Acceptance: one `/ask` call shows a full trace in Langfuse; screenshot saved to `docs/img/`

**M5 acceptance complete (2026-12-18).** Added `langfuse>=5.0,<6` (OpenTelemetry-native
Langfuse v5 SDK), `ObservabilityConfig` in `config/app.yaml` / `src/askdocs/config.py`
(supporting both `LANGFUSE_BASE_URL` and `LANGFUSE_HOST`), `Tracer` / `SpanHandle`
protocols with `NoopTracer` + `LangfuseTracer` (`src/askdocs/obs/tracing.py`), structured
JSON per-request latency and cost logging (`src/askdocs/obs/logging.py`), OpenTelemetry
root-context isolation + `contextvars.copy_context()` thread propagation across
`RetrievalPipeline`, `GroundedGenerator`, and `AskService`, and per-stage p50/p95 latency
plus cost percentiles and opt-in `--trace` eval score attachment in `evals/` on branch
`feat/m5-observability`. `make lint` (ruff + strict mypy across 29 files) and `make test`
(77 offline unit tests) passed, and `make eval-fast` confirmed zero regressions
(`hybrid+rerank`: `Hit@5=1.000`, `MRR@5=0.922`, `p50=2098.3 ms`, `p95=2584.4 ms`).

Live `POST /ask` trace verified in Langfuse Cloud (`trace_id=334a814fa57cee4020c7f3407dd58ee8`,
`4.76 s`, `2,227` input / `185` output tokens, `$0.00`, 2 verified citations) with clean
root `ask` span (`parent=None`) and all 6 child spans (`retrieve_bm25`, `retrieve_dense`,
`fuse`, `rerank`, `generate`, `validate_citations`) directly nested underneath; trace
screenshot saved to `docs/img/langfuse_trace.png`. M6 remains pending and requires a
separate request.

## M6 Eval + CI gate
- [x] `run_eval.py`: deterministic metrics + latency + cost; writes `reports/eval_<sha>.json`
- [x] Ragas runner (faithfulness, answer relevancy, context precision) with disk cache and a max-samples cap
- [x] CI: PR runs `eval-fast`; nightly or label `full-eval` runs `eval-full`
- [x] Commit `reports/baseline.json`; CI fails on threshold breach and prints deltas
- Acceptance: a deliberately broken change (e.g. k=1) makes CI fail; revert makes it pass

**M6 acceptance complete (2026-12-18).** Added `ragas>=0.4,<1` (`ragas 0.4.4`), extended
`EvalConfig` in `config/app.yaml` / `src/askdocs/config.py`, implemented threshold/baseline
regression gating and `reports/eval_<sha>.json` + `.md` generation (`src/askdocs/evals/report.py`),
implemented disk-cached Ragas evaluation (`Faithfulness`, `AnswerRelevancy`, `ContextPrecision`)
behind a swappable `RagasScorer` protocol using `ragas.llms.llm_factory` + local `FastEmbedder`
(`src/askdocs/evals/ragas_runner.py`), upgraded `run_eval.py` for gated `make eval-fast` and
`make eval-full`, and added GitHub Actions CI gates (`.github/workflows/ci.yml` for PR `eval-fast`;
`.github/workflows/eval-full.yml` nightly or on `full-eval` label) on branch `feat/m6-eval-ci-gate`.
`make lint` (ruff + strict mypy across 29 files) and `make test` (85 offline unit tests) passed.

Committed `reports/baseline.json` (`git_sha=8880bec`, `config_hash=84bcb05518aa6d5d`,
`LLM_MODEL=gemini-3.5-flash-lite`, `JUDGE_MODEL=gpt-4o-mini`, 28 Ragas samples):
- **Retrieval (`hybrid+rerank`):** `Hit@5=1.000` (`>= 0.80`), `MRR=0.922` (`>= 0.60`), `eval-fast` `p50=2.15s` / `p95=2.46s`
- **Generation & citations:** `citation_validity_rate=1.000` (`>= 1.00`), `refusal_accuracy=1.000` (`>= 0.80`)
- **Ragas (28 samples):** `faithfulness=0.984` (`>= 0.85`), `answer_relevancy=0.858` (`>= 0.80`), `context_precision=0.902` (`>= 0.70`)
- **Deliberate breakage acceptance:** setting `retrieval.top_k: 1` caused `make eval-fast` to fail
  (exit code 1: `hit_at_5` `-0.133`, `mrr` `-0.056` vs baseline `max_metric_drop_vs_baseline=0.030`);
  reverting to `top_k: 5` restored exit code 0 (`PASS`).
- **Threshold calibration note (Rule 2):** `config/thresholds.yaml` was left untouched; end-to-end
  `eval-full` latency (`p50=5.13s`, `p95=26.27s` under free-tier Gemini API + 503 retries) is
  documented in `docs/RESULTS.md` for human threshold calibration. M7 remains pending and requires
  a separate request.

## M7 Polish
- [x] README: architecture diagram, quickstart, results table, trace screenshot, cost notes
- [x] Optional minimal demo page
- Acceptance: a stranger can run `make up ingest run` and get a cited answer in under 10 minutes

**M7 acceptance complete (2026-12-19).** Added root `README.md` (Mermaid architecture diagram,
<10-minute quickstart with `curl` examples, retrieval ablation + `reports/baseline.json` results
tables, embedded Langfuse trace screenshot `docs/img/langfuse_trace.png`, and cost/latency notes),
implemented a zero-dependency minimal demo page (`src/askdocs/api/demo.py` served at `GET /`,
excluded from OpenAPI, using configured `retrieval.top_k`), added 3 offline FastAPI demo tests in
`tests/test_api.py`, and updated `docs/ARCHITECTURE.md` and `docs/DEVELOPMENT.md` on branch
`feat/m7-polish`.

Verification passed:
- **Offline checks:** `make lint` (`ruff` clean, `mypy --strict` clean across 30 source files),
  `make test` (**88 offline unit tests passed**), `docker compose config --quiet`, and all 14 local
  `README.md` links/images verified on disk.
- **Timed live quickstart (< 1 minute total):** `make up` (`0.0s`), `make ingest` (`24.93s`, 132
  files → 1,234 chunks), FastAPI startup (`< 5s`), `GET /health` (`200 ok`), `GET /` (`200
  text/html`), `POST /ask` answerable (`200`, `refused: false`, verified citation from
  `langfuse/prompt-management/features/caching.mdx`, `trace_id=96cd7e0954580041596e0b43fa4462b7`),
  and `POST /ask` unanswerable (`200`, `refused: true`, `citations: []`, `0` LLM tokens).
- **Regression gate:** `make eval-fast` exited `0` (`PASS`: `Hit@5=1.000`, `MRR=0.944`,
  `p50=1.39s`, `p95=1.55s`). All milestones M0–M7 are complete.
