"""Deterministic evaluation CLI for `make eval-fast` (M2-M6)."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

from askdocs.config import Settings
from askdocs.evals.metrics import (
    RetrievalEvalSummary,
    evaluate_retrieval_results,
    load_golden_dataset,
)
from askdocs.retrieval.pipeline import (
    RetrievalMode,
    RetrievalPipeline,
    build_retrieval_pipeline,
)

_MODES: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid")


def run_fast_eval(
    settings: Settings,
    *,
    pipeline: RetrievalPipeline | None = None,
    top_k: int | None = None,
) -> dict[RetrievalMode, RetrievalEvalSummary]:
    """Run deterministic retrieval eval (bm25, dense, hybrid) with zero LLM calls."""
    k = top_k if top_k is not None else settings.retrieval.top_k
    if k <= 0:
        raise ValueError("top_k must be positive")
    items = load_golden_dataset(Path(settings.eval.golden_path))
    answerable = [item for item in items if item.answerable]

    owned_client = None
    active_pipeline = pipeline
    if active_pipeline is None:
        active_pipeline, owned_client = build_retrieval_pipeline(settings)

    try:
        summaries: dict[RetrievalMode, RetrievalEvalSummary] = {}
        for mode in _MODES:
            retrieved_by_id: dict[str, list[str]] = {}
            latencies_ms: dict[str, float] = {}
            for item in answerable:
                result = active_pipeline.retrieve(item.question, mode=mode, top_k=k)
                retrieved_by_id[item.id] = [rc.chunk.doc for rc in result.chunks]
                latencies_ms[item.id] = result.total_ms
            summaries[mode] = evaluate_retrieval_results(
                mode=mode,
                items=items,
                retrieved_by_id=retrieved_by_id,
                latencies_ms=latencies_ms,
                k=k,
            )
        return summaries
    finally:
        if owned_client is not None:
            owned_client.close()


def format_retrieval_table(summaries: Mapping[RetrievalMode, RetrievalEvalSummary]) -> str:
    """Format bm25 / dense / hybrid retrieval metrics as a readable ASCII table."""
    sample = next(iter(summaries.values()))
    k = sample.k
    header = (
        f"{'Mode':<8} | {'Hit@1':>6} | {'Hit@3':>6} | {f'Hit@{k}':>6} | "
        f"{f'MRR@{k}':>6} | {'Mean ms':>8} | {'p95 ms':>8}"
    )
    divider = "-" * len(header)
    lines = [
        f"eval-fast v0 ({sample.num_questions} answerable questions, k={k})",
        header,
        divider,
    ]
    for mode in _MODES:
        if mode not in summaries:
            continue
        s = summaries[mode]
        lines.append(
            f"{mode:<8} | {s.hit_at_1:>6.3f} | {s.hit_at_3:>6.3f} | {s.hit_at_k:>6.3f} | "
            f"{s.mrr:>6.3f} | {s.mean_latency_ms:>8.1f} | {s.p95_latency_ms:>8.1f}"
        )

    if all(m in summaries for m in _MODES):
        best_single = max(summaries["bm25"].hit_at_k, summaries["dense"].hit_at_k)
        hybrid_hit = summaries["hybrid"].hit_at_k
        verdict = "PASS" if hybrid_hit >= best_single else "BELOW MAX(bm25, dense)"
        lines.append(divider)
        lines.append(
            f"M2 check (hybrid hit@{k} >= max(bm25, dense)): "
            f"{hybrid_hit:.3f} vs {best_single:.3f} -> {verdict}"
        )

    for mode in _MODES:
        if mode not in summaries:
            continue
        misses = [row.id for row in summaries[mode].per_question if row.hit_at_k == 0.0]
        if misses:
            lines.append(f"  {mode} misses@{k}: {', '.join(misses)}")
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
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `make eval-fast`."""
    args = _parse_args(argv)
    if args.mode == "full":
        print("Full Ragas LLM-judged evaluation (`--mode full`) is scheduled for M6.")
        return 2

    settings = Settings()
    summaries = run_fast_eval(settings, top_k=args.k)
    print(format_retrieval_table(summaries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
