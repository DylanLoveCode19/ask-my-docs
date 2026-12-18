"""Deterministic evaluation metrics and golden dataset loading (M2-M6)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class GoldenItem(BaseModel):
    """A single evaluation example loaded from data/eval/golden.jsonl."""

    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    answerable: bool
    gold_docs: list[str]
    reference_answer: str
    tags: list[str]


class StageLatencies(BaseModel):
    """Per-stage latencies in milliseconds (single query or aggregate)."""

    model_config = ConfigDict(frozen=True)

    bm25_ms: float = 0.0
    dense_ms: float = 0.0
    fuse_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0


class QuestionRetrievalResult(BaseModel):
    """Per-question retrieval scores and per-stage latencies."""

    model_config = ConfigDict(frozen=True)

    id: str
    gold_docs: list[str]
    retrieved_docs: list[str]
    hit_at_1: float
    hit_at_3: float
    hit_at_k: float
    reciprocal_rank: float
    latency_ms: float
    stage_latencies: StageLatencies = Field(default_factory=StageLatencies)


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
    mean_stage_ms: StageLatencies = Field(default_factory=StageLatencies)
    p50_stage_ms: StageLatencies = Field(default_factory=StageLatencies)
    p95_stage_ms: StageLatencies = Field(default_factory=StageLatencies)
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


def _aggregate_stage_latencies(
    stages: Sequence[StageLatencies],
) -> tuple[StageLatencies, StageLatencies, StageLatencies]:
    """Compute mean, p50, and p95 StageLatencies across a non-empty sequence."""
    n = len(stages)
    bm25 = [s.bm25_ms for s in stages]
    dense = [s.dense_ms for s in stages]
    fuse = [s.fuse_ms for s in stages]
    rerank = [s.rerank_ms for s in stages]
    total = [s.total_ms for s in stages]

    mean_stage = StageLatencies(
        bm25_ms=sum(bm25) / n,
        dense_ms=sum(dense) / n,
        fuse_ms=sum(fuse) / n,
        rerank_ms=sum(rerank) / n,
        total_ms=sum(total) / n,
    )
    p50_stage = StageLatencies(
        bm25_ms=percentile(bm25, 50.0),
        dense_ms=percentile(dense, 50.0),
        fuse_ms=percentile(fuse, 50.0),
        rerank_ms=percentile(rerank, 50.0),
        total_ms=percentile(total, 50.0),
    )
    p95_stage = StageLatencies(
        bm25_ms=percentile(bm25, 95.0),
        dense_ms=percentile(dense, 95.0),
        fuse_ms=percentile(fuse, 95.0),
        rerank_ms=percentile(rerank, 95.0),
        total_ms=percentile(total, 95.0),
    )
    return mean_stage, p50_stage, p95_stage


def evaluate_retrieval_results(
    mode: str,
    items: Sequence[GoldenItem],
    retrieved_by_id: Mapping[str, Sequence[str]],
    latencies_ms: Mapping[str, float],
    *,
    k: int,
    stage_latencies_ms: Mapping[str, StageLatencies] | None = None,
) -> RetrievalEvalSummary:
    """Compute aggregate hit@1, hit@3, hit@k, MRR@k, and latency stats on answerable items."""
    answerable = [item for item in items if item.answerable]
    if not answerable:
        raise ValueError("Golden dataset contains no answerable items")

    per_question: list[QuestionRetrievalResult] = []
    for item in answerable:
        docs = list(retrieved_by_id.get(item.id, ()))
        latency = float(latencies_ms.get(item.id, 0.0))
        stage = (
            stage_latencies_ms[item.id]
            if stage_latencies_ms is not None and item.id in stage_latencies_ms
            else StageLatencies(total_ms=latency)
        )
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
                stage_latencies=stage,
            )
        )

    n = len(per_question)
    lats = [row.latency_ms for row in per_question]
    mean_stage, p50_stage, p95_stage = _aggregate_stage_latencies(
        [row.stage_latencies for row in per_question]
    )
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
        mean_stage_ms=mean_stage,
        p50_stage_ms=p50_stage,
        p95_stage_ms=p95_stage,
        per_question=per_question,
    )
