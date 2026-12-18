"""Deterministic evaluation metrics and golden dataset loading (M2-M6)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class GoldenItem(BaseModel):
    """A single evaluation example loaded from data/eval/golden.jsonl."""

    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    answerable: bool
    gold_docs: list[str]
    reference_answer: str
    tags: list[str]


class QuestionRetrievalResult(BaseModel):
    """Per-question retrieval scores and latency."""

    model_config = ConfigDict(frozen=True)

    id: str
    gold_docs: list[str]
    retrieved_docs: list[str]
    hit_at_1: float
    hit_at_3: float
    hit_at_k: float
    reciprocal_rank: float
    latency_ms: float


class RetrievalEvalSummary(BaseModel):
    """Aggregate retrieval metrics for one retrieval mode across answerable items."""

    model_config = ConfigDict(frozen=True)

    mode: str
    k: int
    num_questions: int
    hit_at_1: float
    hit_at_3: float
    hit_at_k: float
    mrr: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    per_question: list[QuestionRetrievalResult]


def load_golden_dataset(path: Path) -> list[GoldenItem]:
    """Load and validate all JSONL records from the golden evaluation file."""
    if not path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {path}")
    items: list[GoldenItem] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        items.append(GoldenItem.model_validate(json.loads(line)))
    return items


def hit_at_k(retrieved_docs: Sequence[str], gold_docs: Sequence[str], k: int) -> float:
    """Return 1.0 if any gold document appears in the top-k retrieved docs, else 0.0."""
    if k <= 0 or not gold_docs:
        return 0.0
    gold_set = set(gold_docs)
    return 1.0 if any(doc in gold_set for doc in retrieved_docs[:k]) else 0.0


def reciprocal_rank(
    retrieved_docs: Sequence[str],
    gold_docs: Sequence[str],
    k: int | None = None,
) -> float:
    """Return 1 / rank of the first retrieved chunk matching gold_docs (chunk-rank MRR)."""
    if not gold_docs:
        return 0.0
    gold_set = set(gold_docs)
    window = retrieved_docs if k is None else retrieved_docs[:k]
    for rank, doc in enumerate(window, start=1):
        if doc in gold_set:
            return 1.0 / rank
    return 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0..100) for a sequence of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (pct / 100.0) * (len(ordered) - 1)
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    frac = pos - low
    return float(ordered[low] + frac * (ordered[high] - ordered[low]))


def evaluate_retrieval_results(
    mode: str,
    items: Sequence[GoldenItem],
    retrieved_by_id: Mapping[str, Sequence[str]],
    latencies_ms: Mapping[str, float],
    *,
    k: int,
) -> RetrievalEvalSummary:
    """Compute aggregate hit@1, hit@3, hit@k, MRR@k, and latency stats on answerable items."""
    answerable = [item for item in items if item.answerable]
    if not answerable:
        raise ValueError("Golden dataset contains no answerable items")

    per_question: list[QuestionRetrievalResult] = []
    for item in answerable:
        docs = list(retrieved_by_id.get(item.id, ()))
        latency = float(latencies_ms.get(item.id, 0.0))
        per_question.append(
            QuestionRetrievalResult(
                id=item.id,
                gold_docs=item.gold_docs,
                retrieved_docs=docs[:k],
                hit_at_1=hit_at_k(docs, item.gold_docs, k=1),
                hit_at_3=hit_at_k(docs, item.gold_docs, k=3),
                hit_at_k=hit_at_k(docs, item.gold_docs, k=k),
                reciprocal_rank=reciprocal_rank(docs, item.gold_docs, k=k),
                latency_ms=latency,
            )
        )

    n = len(per_question)
    lats = [row.latency_ms for row in per_question]
    return RetrievalEvalSummary(
        mode=mode,
        k=k,
        num_questions=n,
        hit_at_1=sum(row.hit_at_1 for row in per_question) / n,
        hit_at_3=sum(row.hit_at_3 for row in per_question) / n,
        hit_at_k=sum(row.hit_at_k for row in per_question) / n,
        mrr=sum(row.reciprocal_rank for row in per_question) / n,
        mean_latency_ms=sum(lats) / n,
        p50_latency_ms=percentile(lats, 50.0),
        p95_latency_ms=percentile(lats, 95.0),
        per_question=per_question,
    )
