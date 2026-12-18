"""Offline unit tests for deterministic retrieval metrics and eval-fast v0."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from shutil import copyfile

import pytest

from askdocs.config import GenerationConfig, RetrievalConfig, Settings
from askdocs.evals.metrics import (
    GoldenItem,
    QuestionGenerationResult,
    StageLatencies,
    evaluate_generation_results,
    evaluate_retrieval_results,
    hit_at_k,
    load_golden_dataset,
    percentile,
    reciprocal_rank,
)
from askdocs.evals.run_eval import (
    format_generation_summary,
    format_retrieval_markdown,
    format_retrieval_table,
    run_fast_eval,
)
from askdocs.generation.citations import Citation
from askdocs.generation.llm import TokenUsage
from askdocs.ingest.chunking import Chunk
from askdocs.retrieval.fusion import RetrievedChunk
from askdocs.retrieval.pipeline import RetrievalPipeline

ROOT = Path(__file__).resolve().parents[1]


def test_hit_at_k_and_reciprocal_rank() -> None:
    retrieved = ["doc_a", "doc_a", "doc_b", "doc_c"]

    assert hit_at_k(retrieved, ["doc_b"], k=1) == 0.0
    assert hit_at_k(retrieved, ["doc_b"], k=2) == 0.0
    assert hit_at_k(retrieved, ["doc_b"], k=3) == 1.0
    assert hit_at_k(retrieved, ["doc_z"], k=5) == 0.0

    # Strict chunk-rank MRR: doc_b first appears at 1-based rank 3.
    assert reciprocal_rank(retrieved, ["doc_b"], k=5) == pytest.approx(1 / 3)
    assert reciprocal_rank(retrieved, ["doc_b"], k=2) == 0.0
    # Multi-doc gold set matches the earliest appearing gold doc.
    assert reciprocal_rank(retrieved, ["doc_c", "doc_a"], k=5) == pytest.approx(1.0)


def test_percentile() -> None:
    assert percentile([], 95) == 0.0
    assert percentile([10.0], 95) == 10.0
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50) == pytest.approx(3.0)
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95) == pytest.approx(4.8)


def test_evaluate_retrieval_results_skips_unanswerable_items() -> None:
    items = [
        GoldenItem(
            id="q1",
            question="Q1",
            answerable=True,
            gold_docs=["a.md"],
            reference_answer="A1",
            tags=["ragas"],
        ),
        GoldenItem(
            id="q2",
            question="Q2",
            answerable=True,
            gold_docs=["b.md"],
            reference_answer="A2",
            tags=["langfuse"],
        ),
        GoldenItem(
            id="u1",
            question="Unanswerable",
            answerable=False,
            gold_docs=[],
            reference_answer="",
            tags=["unanswerable"],
        ),
    ]
    retrieved = {
        "q1": ["a.md", "x.md"],
        "q2": ["x.md", "b.md"],
    }
    latencies = {"q1": 10.0, "q2": 30.0}
    stage_latencies = {
        "q1": StageLatencies(bm25_ms=1.0, dense_ms=4.0, fuse_ms=0.2, rerank_ms=5.0, total_ms=10.0),
        "q2": StageLatencies(bm25_ms=3.0, dense_ms=8.0, fuse_ms=0.6, rerank_ms=15.0, total_ms=30.0),
    }

    summary = evaluate_retrieval_results(
        "hybrid+rerank",
        items,
        retrieved,
        latencies,
        k=5,
        stage_latencies_ms=stage_latencies,
    )

    assert summary.num_questions == 2
    assert summary.hit_at_1 == pytest.approx(0.5)
    assert summary.hit_at_3 == pytest.approx(1.0)
    assert summary.hit_at_k == pytest.approx(1.0)
    assert summary.mrr == pytest.approx(0.75)
    assert summary.mean_latency_ms == pytest.approx(20.0)
    assert summary.mean_stage_ms.bm25_ms == pytest.approx(2.0)
    assert summary.mean_stage_ms.dense_ms == pytest.approx(6.0)
    assert summary.mean_stage_ms.fuse_ms == pytest.approx(0.4)
    assert summary.mean_stage_ms.rerank_ms == pytest.approx(10.0)
    assert summary.p50_stage_ms.rerank_ms == pytest.approx(10.0)
    assert summary.p95_stage_ms.rerank_ms == pytest.approx(14.5)


def test_load_real_golden_dataset() -> None:
    items = load_golden_dataset(ROOT / "data/eval/golden.jsonl")
    assert len(items) == 40
    assert sum(1 for item in items if item.answerable) == 30
    assert sum(1 for item in items if not item.answerable) == 10


def test_run_fast_eval_evaluates_all_four_modes_and_formats_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in list(os.environ):
        if name.lower().split("__", maxsplit=1)[0] in Settings.model_fields:
            monkeypatch.delenv(name)
    (tmp_path / "config").mkdir()
    copyfile(ROOT / "config/app.yaml", tmp_path / "config/app.yaml")

    golden_file = tmp_path / "golden.jsonl"
    golden_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "q1",
                        "question": "What is caching TTL?",
                        "answerable": True,
                        "gold_docs": ["langfuse/caching.mdx"],
                        "reference_answer": "60s",
                        "tags": ["langfuse"],
                    }
                ),
                json.dumps(
                    {
                        "id": "u1",
                        "question": "Unanswerable?",
                        "answerable": False,
                        "gold_docs": [],
                        "reference_answer": "",
                        "tags": ["unanswerable"],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVAL__GOLDEN_PATH", str(golden_file))
    settings = Settings()

    hit_chunk = Chunk(
        chunk_id="c1",
        doc="langfuse/caching.mdx",
        source="langfuse",
        heading_path="Caching",
        text="TTL is 60s.",
        start_char=0,
        end_char=11,
        token_count=4,
    )
    miss_chunk = Chunk(
        chunk_id="c2",
        doc="ragas/other.md",
        source="ragas",
        heading_path="Other",
        text="Unrelated.",
        start_char=0,
        end_char=10,
        token_count=2,
    )

    class StubRetriever:
        def __init__(self, chunks: list[Chunk], stage: str) -> None:
            self._chunks = chunks
            self._stage = stage

        def retrieve(self, query: str, top_n: int) -> list[RetrievedChunk]:
            return [
                RetrievedChunk(chunk=c, score=float(10 - i), source_stage=self._stage)
                for i, c in enumerate(self._chunks[:top_n])
            ]

    class FakeReranker:
        def rerank(
            self,
            query: str,
            candidates: Sequence[RetrievedChunk],
            *,
            top_k: int | None = None,
        ) -> list[RetrievedChunk]:
            scored = [
                RetrievedChunk(
                    chunk=item.chunk,
                    score=5.0 if item.chunk.doc == "langfuse/caching.mdx" else -1.0,
                    source_stage="rerank",
                )
                for item in candidates
            ]
            scored.sort(key=lambda item: -item.score)
            return scored if top_k is None else scored[:top_k]

    # Put miss_chunk ahead of hit_chunk in both retrievers so hybrid ranks hit_chunk #2,
    # while FakeReranker promotes hit_chunk to #1.
    pipeline = RetrievalPipeline(
        bm25_retriever=StubRetriever([miss_chunk, hit_chunk], "bm25"),
        dense_retriever=StubRetriever([miss_chunk, hit_chunk], "dense"),
        config=RetrievalConfig(bm25_top_n=5, dense_top_n=5, fusion_top_m=5, top_k=5, rrf_k=60),
        reranker=FakeReranker(),
    )

    summaries = run_fast_eval(settings, pipeline=pipeline)

    assert set(summaries.keys()) == {"bm25", "dense", "hybrid", "hybrid+rerank"}
    assert summaries["bm25"].mrr == pytest.approx(0.5)
    assert summaries["dense"].mrr == pytest.approx(0.5)
    assert summaries["hybrid"].mrr == pytest.approx(0.5)
    assert summaries["hybrid+rerank"].hit_at_1 == pytest.approx(1.0)
    assert summaries["hybrid+rerank"].mrr == pytest.approx(1.0)
    assert summaries["hybrid+rerank"].num_questions == 1

    ascii_table = format_retrieval_table(summaries)
    for token in ("bm25", "dense", "hybrid", "hybrid+rerank", "Rerank ms", "Before/After"):
        assert token in ascii_table

    md_table = format_retrieval_markdown(summaries)
    for token in ("| `bm25` |", "| `dense` |", "| `hybrid` |", "| `hybrid+rerank` |", "Rerank ms"):
        assert token in md_table


def test_evaluate_generation_results_computes_citation_validity_and_refusal_accuracy() -> None:
    chunk = Chunk(
        chunk_id="c1",
        doc="langfuse/caching.mdx",
        source="langfuse",
        heading_path="Caching",
        text="Default cache TTL is 60 seconds in Langfuse SDKs.",
        start_char=0,
        end_char=49,
        token_count=10,
    )
    rc = RetrievedChunk(chunk=chunk, score=5.0, source_stage="rerank")
    gen_config = GenerationConfig()

    rows = [
        QuestionGenerationResult(
            id="q1",
            answerable=True,
            refused=False,
            refusal_reason=None,
            attempts=1,
            citations=[
                Citation(
                    doc="langfuse/caching.mdx",
                    chunk_id="c1",
                    quote="Default cache TTL is 60 seconds in Langfuse SDKs.",
                )
            ],
            citations_valid=True,
            latency_ms=100.0,
            usage=TokenUsage(prompt_tokens=100, completion_tokens=30, cost_usd=0.0001),
        ),
        QuestionGenerationResult(
            id="q2",
            answerable=True,
            refused=True,
            refusal_reason="low_confidence",
            attempts=0,
            citations=[],
            citations_valid=True,
            latency_ms=50.0,
            usage=TokenUsage(),
        ),
        QuestionGenerationResult(
            id="u1",
            answerable=False,
            refused=True,
            refusal_reason="low_confidence",
            attempts=0,
            citations=[],
            citations_valid=True,
            latency_ms=40.0,
            usage=TokenUsage(),
        ),
        QuestionGenerationResult(
            id="u2",
            answerable=False,
            refused=False,
            refusal_reason=None,
            attempts=1,
            citations=[
                Citation(
                    doc="langfuse/caching.mdx",
                    chunk_id="c1",
                    quote="Default cache TTL is 60 seconds in Langfuse SDKs.",
                )
            ],
            citations_valid=True,
            latency_ms=120.0,
            usage=TokenUsage(prompt_tokens=100, completion_tokens=20, cost_usd=0.0001),
        ),
    ]

    summary = evaluate_generation_results(
        rows,
        retrieved_by_id={"q1": [rc], "q2": [], "u1": [], "u2": [rc]},
        config=gen_config,
    )

    assert summary.num_answerable == 2
    assert summary.num_unanswerable == 2
    assert summary.citation_validity_rate == pytest.approx(1.0)
    assert summary.refusal_accuracy == pytest.approx(0.5)
    assert summary.answerable_answered_rate == pytest.approx(0.5)
    assert summary.false_refusal_rate == pytest.approx(0.5)
    assert summary.total_cost_usd == pytest.approx(0.0002)

    rendered = format_generation_summary(summary)
    assert "Citation validity rate" in rendered
    assert "Refusal accuracy" in rendered


def test_evaluate_generation_results_aggregates_stage_latencies_and_cost_percentiles() -> None:
    chunk = Chunk(
        chunk_id="c1",
        doc="langfuse/caching.mdx",
        source="langfuse",
        heading_path="Caching",
        text="Default cache TTL is 60 seconds in Langfuse SDKs.",
        start_char=0,
        end_char=49,
        token_count=10,
    )
    rc = RetrievedChunk(chunk=chunk, score=5.0, source_stage="rerank")
    rows = [
        QuestionGenerationResult(
            id="q1",
            answerable=True,
            refused=False,
            attempts=1,
            citations=[
                Citation(
                    doc="langfuse/caching.mdx",
                    chunk_id="c1",
                    quote="Default cache TTL is 60 seconds in Langfuse SDKs.",
                )
            ],
            citations_valid=True,
            latency_ms=100.0,
            stage_latencies=StageLatencies(
                bm25_ms=1.0,
                dense_ms=5.0,
                fuse_ms=0.1,
                rerank_ms=40.0,
                generate_ms=50.0,
                validate_ms=1.0,
                total_ms=100.0,
            ),
            usage=TokenUsage(prompt_tokens=100, completion_tokens=20, cost_usd=0.001),
        ),
        QuestionGenerationResult(
            id="q2",
            answerable=True,
            refused=False,
            attempts=1,
            citations=[
                Citation(
                    doc="langfuse/caching.mdx",
                    chunk_id="c1",
                    quote="Default cache TTL is 60 seconds in Langfuse SDKs.",
                )
            ],
            citations_valid=True,
            latency_ms=300.0,
            stage_latencies=StageLatencies(
                bm25_ms=3.0,
                dense_ms=15.0,
                fuse_ms=0.3,
                rerank_ms=80.0,
                generate_ms=200.0,
                validate_ms=3.0,
                total_ms=300.0,
            ),
            usage=TokenUsage(prompt_tokens=200, completion_tokens=60, cost_usd=0.003),
        ),
    ]

    summary = evaluate_generation_results(
        rows,
        retrieved_by_id={"q1": [rc], "q2": [rc]},
        config=GenerationConfig(),
    )

    assert summary.mean_stage_ms.generate_ms == pytest.approx(125.0)
    assert summary.p50_stage_ms.generate_ms == pytest.approx(125.0)
    assert summary.p95_stage_ms.generate_ms == pytest.approx(192.5)
    assert summary.p50_stage_ms.rerank_ms == pytest.approx(60.0)
    assert summary.p50_cost_usd == pytest.approx(0.002)
    assert summary.p95_cost_usd == pytest.approx(0.0029)
    rendered = format_generation_summary(summary)
    assert "Stage p50 / p95" in rendered
