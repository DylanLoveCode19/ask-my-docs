"""Deterministic and LLM-judged evaluation suite (M2-M6)."""

from askdocs.evals.metrics import (
    GoldenItem,
    QuestionRetrievalResult,
    RetrievalEvalSummary,
    StageLatencies,
    evaluate_retrieval_results,
    hit_at_k,
    load_golden_dataset,
    percentile,
    reciprocal_rank,
)

__all__ = [
    "GoldenItem",
    "QuestionRetrievalResult",
    "RetrievalEvalSummary",
    "StageLatencies",
    "evaluate_retrieval_results",
    "hit_at_k",
    "load_golden_dataset",
    "percentile",
    "reciprocal_rank",
]
