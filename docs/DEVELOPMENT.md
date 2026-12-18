# Development

M0 provides the installable package, validated configuration, an empty FastAPI
application, offline smoke tests, and PR lint/test automation. M1 adds pinned corpus
sync/loading, heading-aware chunking with stable IDs, and dual Qdrant + BM25s indexing.
M2 adds BM25 + Qdrant dense retrievers, RRF hybrid fusion, and deterministic `eval-fast`
retrieval metrics. M3 adds local ONNX cross-encoder reranking (`BAAI/bge-reranker-base`
via `fastembed`), per-stage latency tracking, and before/after reporting in
`docs/RESULTS.md`. M4 adds grounded JSON generation, citation validation with corrective
retry, a rerank confidence gate, token cost accounting, and the `POST /ask` + `GET /health`
FastAPI endpoints. Langfuse tracing and full Ragas evaluation remain reserved for M5–M6.

## Setup and checks

Prerequisites: Python 3.12, uv, and GNU Make on PATH. Run from the repository root:

```sh
make setup
make lint
make test
```

`make setup` uses `uv sync --locked`; commit `uv.lock` together with dependency
changes. These three Make checks need no `.env`, API keys, downloaded models,
Docker, or external services. Also validate the Compose file with
`docker compose config --quiet` (requires Docker Compose, but no running daemon).
Initial dependency installation requires package-index access.
Tests isolate configuration in a temporary directory and never call an LLM.

On Windows, run the same commands with GNU Make installed. If Make is unavailable,
the equivalent PowerShell commands are:

```powershell
uv sync --locked
uv run ruff check .
uv run mypy src
uv run pytest -q
```

`make run` starts the API on port 8000 with Swagger at `/docs`, serving `GET /health`
and `POST /ask` (requires Qdrant via `make up`, indexed corpus via `make ingest`, and
`LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` in `.env`). `POST /ingest` is optional.
`make up` requires Docker Compose and starts Qdrant with a persistent named volume.
`make ingest` runs `uv run python -m askdocs.ingest` against the local pinned corpus in
`data/corpus/`, rebuilding the Qdrant collection (`askdocs_chunks`) and `data/index/bm25/`
plus `data/index/manifest.json` and printing file/chunk counts. Pass `--sync` (or
`--sync-only`) to re-download the pinned upstream commits from GitHub and regenerate
`data/corpus/SOURCES.md`. `make eval-fast` runs `uv run python -m askdocs.evals.run_eval --mode fast`
against the local BM25 index and running Qdrant instance to report `hit@1`, `hit@3`,
`hit@5`, `MRR@5`, per-stage latencies (`bm25`, `dense`, `fuse`, `rerank`, `total`, `p50`,
`p95`), and before/after rerank deltas for `bm25`, `dense`, `hybrid`, and `hybrid+rerank`
with zero LLM calls (pass `--markdown` for a GitHub-Flavored Markdown table; see
`docs/RESULTS.md`). Run `uv run python -m askdocs.evals.run_eval --mode generation` to
evaluate M4 citation validity and refusal accuracy across all 40 golden questions using
your configured `.env` LLM endpoint. `make eval-full` is reserved for M6.

## Configuration

`askdocs.config.Settings` validates settings when instantiated. Priority is
explicit constructor arguments, environment variables, `.env`, then
`config/app.yaml`. Nested environment overrides use `__`, for example
`RETRIEVAL__TOP_K`. Run from the repository root so relative config paths resolve.
Copy `.env.example` to `.env` when configuring providers; M0 needs no credentials.

Local model names, token budgets, retrieval counts, and default token prices live
in `config/app.yaml`. LLM and judge provider URLs, credentials, and model names
are configured through environment variables or `.env`. Price environment
variables override YAML defaults; set actual provider prices before evaluating
costs. Secret fields are redacted in settings representations.

`config/thresholds.yaml` is human-owned and reserved for evaluation milestones;
M0 does not alter or load it. The golden dataset is also unchanged.

## Dependencies and CI

- FastAPI and Uvicorn provide the ASGI application and local server.
- Pydantic v2 and pydantic-settings with YAML support validate config and load
  `.env`, environment variables, and YAML.
- `qdrant-client`, `bm25s`, and `fastembed` power M1–M3 dense vector indexing, on-disk
  sparse BM25 indexing, local ONNX embeddings (`BAAI/bge-small-en-v1.5`), and local ONNX
  cross-encoder reranking (`BAAI/bge-reranker-base`).
- `openai` provides the OpenAI-compatible LLM client for M4 grounded generation (and will
  be reused for the M6 Ragas judge); `httpx` in the `dev` group backs FastAPI `TestClient`
  in offline API tests.
- Hatchling builds the `src/askdocs` package for editable installs and wheels.
- pytest, Ruff, and mypy provide offline tests, linting, and strict type checking.

Retrieval, model, tracing, and evaluation dependencies will be added when their
milestones use them. CI runs the same three Make targets and Docker Compose
configuration validation on Python 3.12 for pull requests, pushes to `main`, and
manual workflow runs. It uses the official
[setup-uv action](https://docs.astral.sh/uv/guides/integration/github/).
