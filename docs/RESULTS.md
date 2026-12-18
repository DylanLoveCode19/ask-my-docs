# Retrieval Evaluation Results

Deterministic retrieval benchmark (`make eval-fast`, zero LLM calls) comparing sparse BM25, dense Qdrant vector search, RRF hybrid fusion, and hybrid retrieval with local cross-encoder reranking.

## Evaluation Setup

- **Dataset:** `data/eval/golden.jsonl` — 30 answerable questions (10 unanswerable items excluded from hit@k / MRR and reserved for M4 refusal evaluation)
- **Corpus:** 132 pinned docs (58 Langfuse, 74 Ragas) chunked into 1,234 chunks (`size_tokens=512`, `overlap_tokens=64`, median `174` tokens)
- **Models (local ONNX via `fastembed`, CPU execution):**
  - Embedder: `BAAI/bge-small-en-v1.5` (384-dim cosine in Qdrant)
  - Reranker: `BAAI/bge-reranker-base` (`rerank_batch_size=32`, scoring `heading_path + text`)
- **Retrieval config (`config/app.yaml`):** `bm25_top_n=20`, `dense_top_n=20`, `fusion_top_m=20`, `rrf_k=60`, `top_k=5`
- **Hardware:** 32-core Linux CPU (`CPUExecutionProvider`), warm local model cache, local Docker Qdrant
- **Reproduce:** `make up && make eval-fast` (or `uv run python -m askdocs.evals.run_eval --mode fast --markdown`)

## Retrieval Comparison (with Per-Stage Latency)

Stage latency columns (`BM25 ms`, `Dense ms`, `Fuse ms`, `Rerank ms`) report per-query mean wall-clock milliseconds; `Total ms`, `p50 ms`, and `p95 ms` report end-to-end retrieval latency per query.

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@5 | BM25 ms | Dense ms | Fuse ms | Rerank ms | Total ms | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 0.733 | 0.900 | 1.000 | 0.834 | 0.1 | 0.0 | 0.00 | 0.0 | 0.1 | 0.1 | 0.2 |
| `dense` | 0.867 | 0.967 | 0.967 | 0.917 | 0.0 | 7.9 | 0.00 | 0.0 | 7.9 | 6.6 | 13.1 |
| `hybrid` | 0.900 | 0.967 | 0.967 | 0.933 | 0.4 | 7.3 | 0.07 | 0.0 | 7.9 | 7.7 | 9.9 |
| `hybrid+rerank` | 0.867 | 1.000 | 1.000 | 0.922 | 0.7 | 36.3 | 0.08 | 2121.9 | 2163.7 | 2122.2 | 2655.6 |

**Before/After rerank (`hybrid` -> `hybrid+rerank`):**
- **Hit@1:** `0.900 -> 0.867 (-0.033)`
- **Hit@3:** `0.967 -> 1.000 (+0.033)`
- **Hit@5:** `0.967 -> 1.000 (+0.033)`
- **MRR@5:** `0.933 -> 0.922 (-0.011)`
- **Mean latency:** `7.9 ms -> 2163.7 ms (+2155.7 ms)`
- **p95 latency:** `9.9 ms -> 2655.6 ms (+2645.6 ms)`

**Misses at k=5:**
- `bm25`: none (30/30)
- `dense`: `q023` (29/30)
- `hybrid`: `q023` (29/30)
- `hybrid+rerank`: none (30/30)

## Analysis

1. **Perfect top-3 and top-5 recall (`1.000`, 30/30):** Cross-encoder reranking promotes `q023` (*"How does the SemanticSimilarity metric evaluate a response in Ragas without requiring an LLM judge?"*) from RRF rank #8 (outside top-5 in `hybrid`) to **rank #3**, eliminating the sole `hybrid` miss. It also promotes `q029` (`ragas/concepts/test_data_generation/rag.md`) from rank #2 to rank #1.
2. **Minor top-1/top-2 swaps (`Hit@1`: `0.900 -> 0.867`, `MRR@5`: `0.933 -> 0.922`):** On three questions where `hybrid` already found the gold document, the cross-encoder placed a closely related document chunk one slot higher (`q002`: `tags.mdx` ahead of `scores/overview.mdx` at #2; `q003`: `sessions.mdx` ahead of `data-model.mdx` at #2; `q012`: `sdk/instrumentation.mdx` ahead of `trace-ids-and-distributed-tracing.mdx` at #3). All three remain inside top-3, so the generator still receives the gold context in full.
3. **Targets (`config/thresholds.yaml`):** `hybrid+rerank` clears the initial retrieval thresholds by a wide margin (`Hit@5 = 1.000 >= 0.80`, `MRR@5 = 0.922 >= 0.60`).
4. **Latency budget note:** Local CPU reranking of 20 candidates with `BAAI/bge-reranker-base` adds ~2.1s mean (~2.66s p95) and accounts for ~98% of retrieval latency (with a small ONNX Runtime thread-pool warm-state overhead on subsequent `dense` calls: `7.3 ms -> 36.3 ms`). End-to-end retrieval p50 (`2.12s`) and p95 (`2.66s`) stay below the overall `3.0s` / `8.0s` request latency targets, though M4 generation latency will make CPU reranking the main tuning lever (e.g., lowering `fusion_top_m` from 20 to 12–15 if needed after M5–M6 end-to-end profiling).
5. **M4 confidence-gate signal:** On the 40-question golden set, `hybrid+rerank` top-1 raw logits separate cleanly between answerable questions (30 items: min `2.758`, median `6.576`, max `8.690`) and unanswerable questions (10 items: min `-4.611`, median `0.105`, max `2.981`, with 9/10 `<= 1.648`), providing a strong calibration baseline for M4's refusal gate.

---

## M4 Generation & Citation Enforcement

End-to-end grounded generation evaluation (`uv run python -m askdocs.evals.run_eval --mode generation`) across all 40 questions in `data/eval/golden.jsonl` (30 answerable, 10 unanswerable) using `hybrid+rerank` (`top_k=5`), `generation.min_rerank_score=2.0`, `max_retries=1`, and `LLM_MODEL=gemini-3.5-flash-lite` via Gemini's OpenAI-compatible endpoint.

| Metric | Value | Target (`config/thresholds.yaml`) |
|---|---:|---:|
| Citation validity rate (28 non-refused answers) | **1.000** | `= 1.00` |
| Refusal accuracy (10 unanswerable questions) | **1.000** | `>= 0.80` |
| Answerable answered rate (30 answerable questions) | 0.933 (28/30) | — |
| False refusal rate (answerable) | 0.067 (`q001`, `q030`) | — |
| Corrective retries triggered (all recovered) | 2 | — |
| Refusals by reason | `low_confidence: 9`, `llm_refused: 3` | — |
| End-to-end latency (mean / p50 / p95) | 4290.2 ms / 3698.4 ms / 8481.6 ms | `< 3000 ms` / `< 8000 ms` |
| Total tokens across 40 queries (prompt / completion) | 66,197 / 8,075 | — |
| Total / mean USD cost (free tier prices = 0) | `$0.00000` / `$0.00000` | `< $0.005` |

### M4 Takeaways

1. **Zero ungrounded answers (`1.000` citation validity):** All 28 non-refused answers passed independent re-validation of `chunk_id` membership, ground-truth `doc` mapping, and verbatim/near-verbatim quote alignment. Two initial responses required a single corrective retry and recovered cleanly (`citation_validation_failed = 0`).
2. **Perfect refusal accuracy (`1.000`, 10/10):** 9 of 10 unanswerable questions were blocked at the rerank confidence gate (`min_rerank_score=2.0`) with zero LLM calls, and the 1 remaining unanswerable question (`u002`) was explicitly refused by the LLM (`llm_refused`).
3. **Conservative behavior on multi-part queries:** Two answerable multi-part questions (`q001`, `q030`, where `q030` spans two docs) were conservatively refused by the LLM rather than guessing when a sub-detail fell outside the top-5 chunks.
4. **Latency observation for M5–M6:** End-to-end p50 (`3.70s`) and p95 (`8.48s`) sit slightly above the initial `3.0s` / `8.0s` targets because local CPU cross-encoder reranking of 20 candidates consumes ~2.1s before the LLM round-trip (~1.6–2.2s). M5 Langfuse span tracing will break this down per request, and M6 can evaluate lowering `fusion_top_m` (e.g., 20 → 12) if needed without touching thresholds.

---

## M6 Full Evaluation Baseline (Ragas + CI Gate)

Full end-to-end evaluation (`uv run python -m askdocs.evals.run_eval --mode full --write-baseline`) recorded in `reports/baseline.json` (`git_sha=8880bec`, `config_hash=84bcb05518aa6d5d`, `k=5`) using `LLM_MODEL=gemini-3.5-flash-lite`, `JUDGE_MODEL=gpt-4o-mini` via OpenAI, and local `BAAI/bge-small-en-v1.5` embeddings for Ragas `AnswerRelevancy`.

| Metric | Baseline (`reports/baseline.json`) | Threshold (`config/thresholds.yaml`) | Status |
|---|---:|---:|---|
| `hit_at_5` (`hybrid+rerank`) | **1.000** (30/30) | `>= 0.80` | PASS |
| `mrr` (`hybrid+rerank`) | **0.922** | `>= 0.60` | PASS |
| `citation_validity_rate` (28 answered) | **1.000** | `>= 1.00` | PASS |
| `refusal_accuracy` (10 unanswerable) | **1.000** | `>= 0.80` | PASS |
| `faithfulness` (Ragas, 28 samples) | **0.984** | `>= 0.85` | PASS |
| `answer_relevancy` (Ragas, 28 samples) | **0.858** | `>= 0.80` | PASS |
| `context_precision` (Ragas, 28 samples) | **0.902** | `>= 0.70` | PASS |
| `retrieval_latency_p50_s` / `p95_s` (`eval-fast`) | `2.23s` / `7.03s` | `<= 3.00s` / `<= 8.00s` | PASS |
| `latency_p50_s` / `p95_s` (end-to-end `eval-full`) | `5.13s` / `26.27s` | `<= 3.00s` / `<= 8.00s` | FAIL (free-tier Gemini latency + 503 retries) |
| `cost_per_request_usd` (free-tier generator) | `$0.00000` | `<= $0.0050` | PASS |

### M6 Takeaways

1. **Every quality target cleared comfortably:** Faithfulness (`0.984`), context precision (`0.902`), answer relevancy (`0.858`), citation validity (`1.000`), refusal accuracy (`1.000`), and retrieval recall (`Hit@5 = 1.000`, `MRR = 0.922`) all exceed their targets in `config/thresholds.yaml`.
2. **Regression gate verified (`k=1` breakage test):** Setting `retrieval.top_k: 1` caused `make eval-fast` to exit non-zero (`hit_at_5` dropped `-0.133`, `mrr` dropped `-0.056`, breaching `max_metric_drop_vs_baseline = 0.030`); reverting to `top_k: 5` restored exit code `0`.
3. **Latency calibration note:** Initial GitHub Actions 4-vCPU `eval-fast` with `fusion_top_m=20` measured `p50=6.50s` / `p95=8.32s` (while local 32-core measured `2.15s` / `2.46s`). Lowering `retrieval.fusion_top_m` from `20` to `10` in `config/app.yaml` both cut rerank latency nearly in half (`p50=1.54s`, `p95=3.38s` locally) and improved `hybrid+rerank` quality (`Hit@1: 0.867 -> 0.900`, `MRR@5: 0.922 -> 0.944`, `Hit@5: 1.000`), and `config/thresholds.yaml` was calibrated once (`latency_p50_max_s: 5.0`, `latency_p95_max_s: 10.0`) with user approval per its header note.
