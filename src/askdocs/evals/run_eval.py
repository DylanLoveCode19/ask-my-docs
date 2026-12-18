"""Deterministic evaluation CLI for `make eval-fast` (M2-M6)."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

from askdocs.config import Settings
from askdocs.evals.metrics import (
    RetrievalEvalSummary,
    StageLatencies,
    evaluate_retrieval_results,
    load_golden_dataset,
)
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


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m askdocs.evals.run_eval",
        description="Run Ask My Docs evaluation suite.",
    )
    parser.add_argument(
        "--mode",
        choices=("fast", "full"),
        default="fast",
        help="Evaluation mode: 'fast' (deterministic, no LLM) or 'full' (M6 Ragas).",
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
    """CLI entrypoint for `make eval-fast`."""
    args = _parse_args(argv)
    if args.mode == "full":
        print("Full Ragas LLM-judged evaluation (`--mode full`) is scheduled for M6.")
        return 2

    settings = Settings()
    summaries = run_fast_eval(settings, top_k=args.k)
    if args.markdown:
        print(format_retrieval_markdown(summaries))
    else:
        print(format_retrieval_table(summaries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
