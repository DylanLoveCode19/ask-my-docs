"""Deterministic evaluation CLI for `make eval-fast` (M2-M6)."""

from __future__ import annotations

import argparse
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from askdocs.config import Settings
from askdocs.evals.metrics import (
    GenerationEvalSummary,
    QuestionGenerationResult,
    RetrievalEvalSummary,
    StageLatencies,
    evaluate_generation_results,
    evaluate_retrieval_results,
    load_golden_dataset,
)
from askdocs.generation.citations import GroundedGenerator
from askdocs.generation.llm import LLMClient, OpenAILLMClient
from askdocs.retrieval.fusion import RetrievedChunk
from askdocs.retrieval.pipeline import (
    RetrievalMode,
    RetrievalPipeline,
    build_retrieval_pipeline,
)

_MODES: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid", "hybrid+rerank")


def run_fast_eval(
    settings: Settings,
    *,
    pipeline: RetrievalPipeline | None = None,
    top_k: int | None = None,
    modes: Sequence[RetrievalMode] | None = None,
) -> dict[RetrievalMode, RetrievalEvalSummary]:
    """Run deterministic retrieval eval (bm25, dense, hybrid, hybrid+rerank) with zero LLM calls."""
    k = top_k if top_k is not None else settings.retrieval.top_k
    if k <= 0:
        raise ValueError("top_k must be positive")
    active_modes: tuple[RetrievalMode, ...] = tuple(modes) if modes is not None else _MODES
    if not active_modes:
        raise ValueError("modes must not be empty")

    items = load_golden_dataset(Path(settings.eval.golden_path))
    answerable = [item for item in items if item.answerable]

    owned_client = None
    active_pipeline = pipeline
    if active_pipeline is None:
        active_pipeline, owned_client = build_retrieval_pipeline(
            settings,
            enable_reranker="hybrid+rerank" in active_modes,
        )

    try:
        summaries: dict[RetrievalMode, RetrievalEvalSummary] = {}
        for mode in active_modes:
            retrieved_by_id: dict[str, list[str]] = {}
            latencies_ms: dict[str, float] = {}
            stage_latencies_ms: dict[str, StageLatencies] = {}
            for item in answerable:
                result = active_pipeline.retrieve(item.question, mode=mode, top_k=k)
                retrieved_by_id[item.id] = [rc.chunk.doc for rc in result.chunks]
                latencies_ms[item.id] = result.total_ms
                stage_latencies_ms[item.id] = StageLatencies(
                    bm25_ms=result.bm25_ms,
                    dense_ms=result.dense_ms,
                    fuse_ms=result.fuse_ms,
                    rerank_ms=result.rerank_ms,
                    total_ms=result.total_ms,
                )
            summaries[mode] = evaluate_retrieval_results(
                mode=mode,
                items=items,
                retrieved_by_id=retrieved_by_id,
                latencies_ms=latencies_ms,
                k=k,
                stage_latencies_ms=stage_latencies_ms,
            )
        return summaries
    finally:
        if owned_client is not None:
            owned_client.close()


def _ordered_modes(summaries: Mapping[RetrievalMode, RetrievalEvalSummary]) -> list[RetrievalMode]:
    return [mode for mode in _MODES if mode in summaries]


def _format_delta(after: float, before: float, *, unit: str = "", precision: int = 3) -> str:
    diff = after - before
    sign = "+" if diff >= 0 else ""
    suffix = f" {unit}" if unit else ""
    return (
        f"{before:.{precision}f}{suffix} -> {after:.{precision}f}{suffix} "
        f"({sign}{diff:.{precision}f}{suffix})"
    )


def format_retrieval_table(summaries: Mapping[RetrievalMode, RetrievalEvalSummary]) -> str:
    """Format bm25 / dense / hybrid / hybrid+rerank metrics and per-stage latencies as ASCII."""
    sample = next(iter(summaries.values()))
    k = sample.k
    header = (
        f"{'Mode':<13} | {'Hit@1':>6} | {'Hit@3':>6} | {f'Hit@{k}':>6} | "
        f"{f'MRR@{k}':>6} | {'BM25 ms':>7} | {'Dense ms':>8} | {'Fuse ms':>7} | "
        f"{'Rerank ms':>9} | {'Total ms':>8} | {'p50 ms':>7} | {'p95 ms':>7}"
    )
    divider = "-" * len(header)
    lines = [
        f"eval-fast ({sample.num_questions} answerable questions, k={k})",
        header,
        divider,
    ]
    for mode in _ordered_modes(summaries):
        s = summaries[mode]
        st = s.mean_stage_ms
        lines.append(
            f"{mode:<13} | {s.hit_at_1:>6.3f} | {s.hit_at_3:>6.3f} | {s.hit_at_k:>6.3f} | "
            f"{s.mrr:>6.3f} | {st.bm25_ms:>7.1f} | {st.dense_ms:>8.1f} | {st.fuse_ms:>7.2f} | "
            f"{st.rerank_ms:>9.1f} | {s.mean_latency_ms:>8.1f} | "
            f"{s.p50_latency_ms:>7.1f} | {s.p95_latency_ms:>7.1f}"
        )

    if "hybrid" in summaries and "hybrid+rerank" in summaries:
        before = summaries["hybrid"]
        after = summaries["hybrid+rerank"]
        lines.append(divider)
        lines.append("Before/After rerank (hybrid -> hybrid+rerank):")
        lines.append(f"  Hit@1:        {_format_delta(after.hit_at_1, before.hit_at_1)}")
        lines.append(f"  Hit@3:        {_format_delta(after.hit_at_3, before.hit_at_3)}")
        lines.append(f"  Hit@{k}:        {_format_delta(after.hit_at_k, before.hit_at_k)}")
        lines.append(f"  MRR@{k}:        {_format_delta(after.mrr, before.mrr)}")
        mean_delta = _format_delta(
            after.mean_latency_ms, before.mean_latency_ms, unit="ms", precision=1
        )
        p95_delta = _format_delta(
            after.p95_latency_ms, before.p95_latency_ms, unit="ms", precision=1
        )
        lines.append(f"  Mean latency: {mean_delta}")
        lines.append(f"  p95 latency:  {p95_delta}")

    for mode in _ordered_modes(summaries):
        misses = [row.id for row in summaries[mode].per_question if row.hit_at_k == 0.0]
        if misses:
            lines.append(f"  {mode} misses@{k}: {', '.join(misses)}")
    return "\n".join(lines)


def format_retrieval_markdown(summaries: Mapping[RetrievalMode, RetrievalEvalSummary]) -> str:
    """Format retrieval comparison metrics and per-stage latencies as a Markdown table."""
    sample = next(iter(summaries.values()))
    k = sample.k
    lines = [
        (
            f"| Mode | Hit@1 | Hit@3 | Hit@{k} | MRR@{k} | "
            "BM25 ms | Dense ms | Fuse ms | Rerank ms | Total ms | p50 ms | p95 ms |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in _ordered_modes(summaries):
        s = summaries[mode]
        st = s.mean_stage_ms
        lines.append(
            f"| `{mode}` | {s.hit_at_1:.3f} | {s.hit_at_3:.3f} | {s.hit_at_k:.3f} | "
            f"{s.mrr:.3f} | {st.bm25_ms:.1f} | {st.dense_ms:.1f} | {st.fuse_ms:.2f} | "
            f"{st.rerank_ms:.1f} | {s.mean_latency_ms:.1f} | "
            f"{s.p50_latency_ms:.1f} | {s.p95_latency_ms:.1f} |"
        )

    if "hybrid" in summaries and "hybrid+rerank" in summaries:
        before = summaries["hybrid"]
        after = summaries["hybrid+rerank"]
        mean_delta = _format_delta(
            after.mean_latency_ms, before.mean_latency_ms, unit="ms", precision=1
        )
        p95_delta = _format_delta(
            after.p95_latency_ms, before.p95_latency_ms, unit="ms", precision=1
        )
        lines.extend(
            [
                "",
                "**Before/After rerank (`hybrid` -> `hybrid+rerank`):**",
                f"- Hit@1: {_format_delta(after.hit_at_1, before.hit_at_1)}",
                f"- Hit@3: {_format_delta(after.hit_at_3, before.hit_at_3)}",
                f"- Hit@{k}: {_format_delta(after.hit_at_k, before.hit_at_k)}",
                f"- MRR@{k}: {_format_delta(after.mrr, before.mrr)}",
                f"- Mean latency: {mean_delta}",
                f"- p95 latency: {p95_delta}",
            ]
        )
    return "\n".join(lines)


def run_generation_eval(
    settings: Settings,
    *,
    pipeline: RetrievalPipeline | None = None,
    llm_client: LLMClient | None = None,
    top_k: int | None = None,
) -> GenerationEvalSummary:
    """Run grounded generation + citation enforcement across all golden questions."""
    k = top_k if top_k is not None else settings.retrieval.top_k
    if k <= 0:
        raise ValueError("top_k must be positive")
    items = load_golden_dataset(Path(settings.eval.golden_path))

    owned_client = None
    active_pipeline = pipeline
    if active_pipeline is None:
        active_pipeline, owned_client = build_retrieval_pipeline(settings, enable_reranker=True)

    active_llm = llm_client or OpenAILLMClient.from_settings(settings)
    generator = GroundedGenerator(
        llm_client=active_llm,
        config=settings.generation,
        price_input_per_m=settings.llm_price_input_per_m,
        price_output_per_m=settings.llm_price_output_per_m,
    )

    try:
        rows: list[QuestionGenerationResult] = []
        retrieved_by_id: dict[str, list[RetrievedChunk]] = {}
        for item in items:
            started = time.perf_counter()
            retrieval = active_pipeline.retrieve(item.question, mode="hybrid+rerank", top_k=k)
            generation = generator.generate(item.question, retrieval.chunks)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            retrieved_by_id[item.id] = list(retrieval.chunks)
            rows.append(
                QuestionGenerationResult(
                    id=item.id,
                    answerable=item.answerable,
                    refused=generation.refused,
                    refusal_reason=generation.refusal_reason,
                    attempts=generation.attempts,
                    citations=generation.citations,
                    citations_valid=True,
                    latency_ms=elapsed_ms,
                    usage=generation.usage,
                )
            )
        return evaluate_generation_results(
            rows,
            retrieved_by_id=retrieved_by_id,
            config=settings.generation,
        )
    finally:
        if owned_client is not None:
            owned_client.close()


def format_generation_summary(summary: GenerationEvalSummary) -> str:
    """Format M4 generation, citation validity, refusal accuracy, and latency summary."""
    total_q = summary.num_answerable + summary.num_unanswerable
    lines = [
        f"eval-generation ({total_q} questions: {summary.num_answerable} answerable, "
        f"{summary.num_unanswerable} unanswerable)",
        f"  Citation validity rate:   {summary.citation_validity_rate:.3f} "
        f"({summary.answered_count} non-refused answers)",
        f"  Refusal accuracy:         {summary.refusal_accuracy:.3f} "
        f"(unanswerable refused)",
        f"  Answerable answered rate: {summary.answerable_answered_rate:.3f} "
        f"(false refusal rate: {summary.false_refusal_rate:.3f})",
        f"  Corrective retries used:  {summary.retry_count}",
        f"  Refusals by reason:       {summary.refusals_by_reason}",
        f"  Latency mean / p50 / p95: {summary.mean_latency_ms:.1f} ms / "
        f"{summary.p50_latency_ms:.1f} ms / {summary.p95_latency_ms:.1f} ms",
        f"  Tokens (in / out):        {summary.total_prompt_tokens} / "
        f"{summary.total_completion_tokens}",
        f"  Cost (total / mean):      ${summary.total_cost_usd:.5f} / "
        f"${summary.mean_cost_usd:.5f}",
    ]
    false_refusals = [r.id for r in summary.per_question if r.answerable and r.refused]
    missed_refusals = [r.id for r in summary.per_question if not r.answerable and not r.refused]
    invalid_cites = [r.id for r in summary.per_question if not r.citations_valid]
    if false_refusals:
        lines.append(f"  False refusals (answerable): {', '.join(false_refusals)}")
    if missed_refusals:
        lines.append(f"  Missed refusals (unanswerable): {', '.join(missed_refusals)}")
    if invalid_cites:
        lines.append(f"  Invalid citations: {', '.join(invalid_cites)}")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m askdocs.evals.run_eval",
        description="Run Ask My Docs evaluation suite.",
    )
    parser.add_argument(
        "--mode",
        choices=("fast", "generation", "full"),
        default="fast",
        help=(
            "Evaluation mode: 'fast' (deterministic retrieval, no LLM), "
            "'generation' (M4 citation & refusal eval), or 'full' (M6 Ragas)."
        ),
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Override retrieval top-k for hit@k and MRR@k.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Output the comparison table as GitHub-Flavored Markdown.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `make eval-fast` and `--mode generation`."""
    args = _parse_args(argv)
    if args.mode == "full":
        print("Full Ragas LLM-judged evaluation (`--mode full`) is scheduled for M6.")
        return 2

    settings = Settings()
    if args.mode == "generation":
        gen_summary = run_generation_eval(settings, top_k=args.k)
        print(format_generation_summary(gen_summary))
        return 0

    summaries = run_fast_eval(settings, top_k=args.k)
    if args.markdown:
        print(format_retrieval_markdown(summaries))
    else:
        print(format_retrieval_table(summaries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
