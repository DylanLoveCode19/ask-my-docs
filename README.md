# Ask My Docs

A production-style Retrieval-Augmented Generation (RAG) service that answers questions about the **Langfuse** and **Ragas** documentation with **hybrid retrieval** (BM25 + dense vector search + Reciprocal Rank Fusion), **local cross-encoder reranking**, **enforced verbatim citations**, **Langfuse tracing**, and a **CI-gated evaluation pipeline**.

- **Grounded or refused, never guessed:** Every non-refused answer must cite chunk IDs from the retrieved context with verified verbatim (or >=90% token-aligned) quotes. Low-confidence queries are refused before calling the LLM; invalid citations trigger one corrective retry and otherwise refuse.
- **Near-zero marginal cost:** Embeddings (`BAAI/bge-small-en-v1.5`) and cross-encoder reranking (`BAAI/bge-reranker-base`) run locally via ONNX (`fastembed`). Only generation and LLM-judged Ragas metrics call an OpenAI-compatible API.
- **Reproducible & CI-gated:** 132 pinned Markdown/MDX docs (1,234 chunks), a 40-question human-owned golden set, zero-LLM `eval-fast` on every PR, and disk-cached `eval-full` (Ragas) nightly or on the `full-eval` PR label.

---

## Architecture

```mermaid
flowchart LR
    Q["User Question (POST /ask)"] --> B["BM25 Top-20 (bm25s)"]
    Q --> E["Local Embed (bge-small-en-v1.5)"] --> D["Dense Top-20 (Qdrant)"]
    B --> F["RRF Fusion (k=60) -> Top-10"]
    D --> F
    F --> R["Cross-Encoder Rerank (bge-reranker-base) -> Top-5"]
    R --> G{"Confidence Gate (score >= 2.0)?"}
    G -- No --> REF1["Refuse (0 LLM tokens)"]
    G -- Yes --> LLM["Generate JSON (OpenAI-compatible LLM)"]
    LLM --> V{"Validate Citations (IDs + Verbatim Quotes)"}
    V -- Pass --> OK["Cited Answer + Langfuse trace_id"]
    V -- Fail --> RT["Corrective Retry (max 1)"]
    RT --> V2{"Valid?"}
    V2 -- Yes --> OK
    V2 -- No --> REF2["Refuse"]
```

**Core stack:** Python 3.12 · `uv` · FastAPI · Pydantic v2 · Qdrant (Docker) · `bm25s` · `fastembed` · OpenAI-compatible LLM/judge · Langfuse v5 (OpenTelemetry) · Ragas v0.4 · GitHub Actions.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/SPEC.md](docs/SPEC.md) for detailed design decisions.

---

## Quickstart (< 10 Minutes)

### Prerequisites
- Python 3.12, [`uv`](https://docs.astral.sh/uv/), Docker Compose, and GNU Make
- Any OpenAI-compatible LLM API key (e.g., Gemini, Groq, OpenRouter, or OpenAI)

### 1. Install dependencies & configure `.env`

```bash
make setup
cp .env.example .env
```

Edit `.env` and fill in your LLM endpoint (Langfuse and Judge keys are optional for local `/ask` usage — the service automatically uses a zero-network `NoopTracer` when Langfuse keys are blank):

```env
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_API_KEY=your-api-key
LLM_MODEL=gemini-2.5-flash-lite
LLM_PRICE_INPUT_PER_M=0
LLM_PRICE_OUTPUT_PER_M=0
```

### 2. Start Qdrant, index the pinned corpus, and run the API

```bash
make up      # starts Qdrant on http://localhost:6333
make ingest  # indexes 132 pinned docs -> 1,234 chunks into Qdrant + data/index/bm25/
make run     # starts FastAPI on http://localhost:8000
```

> First-run note: `make ingest` and the first `/ask` request download the local ONNX models (`BAAI/bge-small-en-v1.5` and `BAAI/bge-reranker-base`) into your local cache once.

### 3. Try it (Demo UI or `curl`)

- **Minimal Demo UI:** open [http://localhost:8000/](http://localhost:8000/)
- **Interactive Swagger UI:** open [http://localhost:8000/docs](http://localhost:8000/docs)

**Health check:**
```bash
curl -s http://localhost:8000/health
```
```json
{
  "status": "ok",
  "qdrant_ok": true,
  "bm25_loaded": true,
  "reranker_loaded": true,
  "llm_configured": true
}
```

**Ask an answerable question:**
```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the default prompt cache TTL in Langfuse SDKs?", "top_k": 5}'
```
```json
{
  "answer": "The default cache TTL (Time To Live) is 60 seconds.",
  "citations": [
    {
      "doc": "langfuse/prompt-management/features/caching.mdx",
      "chunk_id": "d249b2d9fcbcfe43",
      "quote": "The default cache TTL (Time To Live) is 60 seconds."
    }
  ],
  "refused": false,
  "trace_id": "96cd7e0954580041596e0b43fa4462b7",
  "latency_ms": 2840,
  "usage": {
    "prompt_tokens": 1903,
    "completion_tokens": 90,
    "cost_usd": 0.0
  }
}
```

**Ask an unanswerable question (refused at confidence gate with 0 LLM tokens):**
```bash
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Does Ragas have an official Rust SDK?"}'
```
```json
{
  "answer": "The indexed Langfuse and Ragas documentation does not contain enough information to answer this question.",
  "citations": [],
  "refused": true,
  "trace_id": "30c3fcf1b5be98dc47b899bc9e79ff52",
  "latency_ms": 1197,
  "usage": {
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "cost_usd": 0.0
  }
}
```

### 4. Run offline checks & evaluations

```bash
make lint       # ruff check . + mypy --strict src (no network)
make test       # 88 offline unit tests with fake LLM/embedder/reranker/judge
make eval-fast  # deterministic retrieval eval + CI gate (zero LLM calls)
make eval-full  # retrieval + generation + cached Ragas judge + CI gate
```

---

## Evaluation Results

Benchmarked on `data/eval/golden.jsonl` (**40 questions**: 30 answerable, 10 unanswerable) over **132 pinned docs** (58 Langfuse, 74 Ragas; 1,234 chunks). Full breakdowns and error analysis live in [docs/RESULTS.md](docs/RESULTS.md) and [reports/baseline.json](reports/baseline.json).

### Retrieval Ablation (`make eval-fast`, zero LLM calls)

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Local p50 | Local p95 | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `bm25` | 0.733 | 0.900 | 1.000 | 0.834 | 0.1 ms | 0.2 ms | Fast exact lexical match |
| `dense` | 0.867 | 0.967 | 0.967 | 0.917 | 6.6 ms | 13.1 ms | Misses exact camelCase `q023` |
| `hybrid` (RRF) | 0.900 | 0.967 | 0.967 | 0.933 | 7.7 ms | 9.9 ms | Best un-reranked MRR |
| `hybrid+rerank` (`fusion_top_m=20`, M3/M6 baseline) | 0.867 | 1.000 | 1.000 | 0.922 | 2,122 ms | 2,656 ms | Promotes `q023` from #8 to #3 |
| `hybrid+rerank` (`fusion_top_m=10`, current default) | **0.900** | **1.000** | **1.000** | **0.944** | **1,540 ms** | **3,380 ms** | Faster CPU rerank + higher MRR |

### End-to-End Quality & CI Gate ([reports/baseline.json](reports/baseline.json))

Evaluated with `LLM_MODEL=gemini-3.5-flash-lite` (generator), `JUDGE_MODEL=gpt-4o-mini` (Ragas judge), and local `BAAI/bge-small-en-v1.5` embeddings.

| Metric | Baseline | Threshold (`config/thresholds.yaml`) | Gate |
|---|---:|---:|---|
| Retrieval `hit_at_5` (`hybrid+rerank`) | **1.000** (30/30) | `>= 0.80` | PASS |
| Retrieval `mrr` (`hybrid+rerank`) | **0.922** (`0.944` @ `m=10`) | `>= 0.60` | PASS |
| Citation validity rate (28 answered) | **1.000** | `= 1.00` | PASS |
| Refusal accuracy (10 unanswerable) | **1.000** (10/10) | `>= 0.80` | PASS |
| Ragas `faithfulness` (28 samples) | **0.984** | `>= 0.85` | PASS |
| Ragas `answer_relevancy` (28 samples) | **0.858** | `>= 0.80` | PASS |
| Ragas `context_precision` (28 samples) | **0.902** | `>= 0.70` | PASS |
| Retrieval latency p50 / p95 (`eval-fast`, `m=10`) | **1.54s / 3.38s** (local) | `<= 5.00s / <= 10.00s` | PASS |
| Cost per request (free-tier generator) | **$0.00000** | `<= $0.0050` | PASS |

**CI Gating (`.github/workflows/`):**
- **Every PR ([ci.yml](.github/workflows/ci.yml)):** runs `make lint`, `make test`, Docker Compose validation, and `make eval-fast` against a Qdrant service container with cached ONNX models. Fails on any threshold breach or `> 0.03` drop vs `reports/baseline.json`, and posts a markdown delta table on the PR.
- **Nightly / `full-eval` PR label ([eval-full.yml](.github/workflows/eval-full.yml)):** runs `make eval-full` with cached LLM + Ragas judge outputs (`data/eval/.cache/`), uploads `reports/eval_<sha>.json` + `.md`, and gates on full quality metrics.

---

## Observability & Tracing

Every `/ask` request emits:
1. **One Langfuse v5 trace** (when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set) with root span `ask` and 6 child spans: `retrieve_bm25`, `retrieve_dense`, `fuse`, `rerank`, `generate` (model, token usage, computed USD cost), and `validate_citations`. The trace ID is returned directly in `AskResponse.trace_id`.
2. **One structured JSON log line** on logger `askdocs.requests` containing per-stage milliseconds, citation count, refusal reason, token counts, and USD cost.

![Langfuse trace of a live POST /ask request showing root ask span and all 6 child spans](docs/img/langfuse_trace.png)

---

## Cost & Latency Notes

- **Zero retrieval API cost:** Embeddings (`BAAI/bge-small-en-v1.5`) and cross-encoder reranking (`BAAI/bge-reranker-base`) execute locally on CPU via ONNX Runtime (`fastembed`).
- **Zero-token refusals:** The pre-generation rerank confidence gate (`generation.min_rerank_score: 2.0`) rejected **9 of 10** unanswerable golden queries before making any LLM call.
- **Per-request generation cost:** Each answered `/ask` call averages ~2,200 input tokens and ~260 output tokens (top-5 chunks + JSON schema instructions):

| Generator Model | Input / Output Price (per 1M) | Est. Cost / Request | 40-Question `eval-full` (Gen Only) | Budget (`<= $0.005/req`) |
|---|---:|---:|---:|---|
| Free-tier Gemini (`.env` default) | `$0.00 / $0.00` | `$0.00000` | `$0.000` | PASS |
| `gpt-4o-mini` (illustrative paid) | `$0.15 / $0.60` | `~$0.00049` | `~$0.015` | PASS (~10x under) |

- **Eval cost control:** `make eval-fast` makes **0 LLM calls** (safe on every commit/PR). `make eval-full` persists generation and Ragas judge outputs in `data/eval/.cache/` keyed by `(question, config_hash)` and caps judge calls via `eval.ragas_max_samples` (default `30`), avoiding repeated judge spend across unchanged runs.
- **CPU latency lever:** Local CPU cross-encoder reranking accounts for most retrieval latency. Lowering `retrieval.fusion_top_m` from `20` to `10` in [config/app.yaml](config/app.yaml) cut CPU rerank time nearly in half (keeping 4-vCPU GitHub Actions CI well within the `5.0s / 10.0s` gate) while improving `Hit@1` (`0.867 -> 0.900`) and `MRR@5` (`0.922 -> 0.944`).

---

## Repository Layout

```text
src/askdocs/
  config.py          # pydantic-settings loading config/app.yaml + .env overrides
  ingest/            # pinned corpus sync, heading-aware chunker, Qdrant + BM25s indexer
  retrieval/         # bm25.py, dense.py, fusion.py (RRF), rerank.py, pipeline.py
  generation/        # prompts.py, llm.py (OpenAI-compat), citations.py (validator + retry)
  obs/               # tracing.py (Langfuse v5 / NoopTracer), cost.py, logging.py
  api/               # main.py (FastAPI), schemas.py, demo.py (GET / demo page)
  evals/             # run_eval.py, metrics.py, ragas_runner.py, report.py
config/              # app.yaml (all knobs & prices), thresholds.yaml (human-owned CI targets)
data/corpus/         # 132 pinned Langfuse & Ragas docs + SOURCES.md
data/eval/           # golden.jsonl (40 questions, human-owned)
reports/             # committed baseline.json (eval_<sha>.* gitignored)
tests/               # 88 offline unit tests (no network, no LLM calls)
docs/                # SPEC.md, ARCHITECTURE.md, RESULTS.md, DEVELOPMENT.md, PLAN.md, img/
```

### Further Reading
- [docs/SPEC.md](docs/SPEC.md) — API contract, citation enforcement rules, and targets
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — component architecture and design decisions
- [docs/RESULTS.md](docs/RESULTS.md) — full retrieval ablation, M4 generation, and M6 Ragas results
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) — setup, configuration precedence, Windows notes, and dependency rationale
- [docs/PLAN.md](docs/PLAN.md) — milestone history and acceptance records (M0–M7)
