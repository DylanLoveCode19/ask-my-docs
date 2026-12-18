"""Offline unit tests for cross-encoder reranking interface and implementation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pytest

from askdocs.ingest.chunking import Chunk
from askdocs.retrieval.fusion import RetrievedChunk
from askdocs.retrieval.rerank import FastEmbedReranker, Reranker, rerank_by_scores


def _rc(
    chunk_id: str,
    *,
    doc: str | None = None,
    heading: str = "Heading",
    text: str | None = None,
    score: float = 0.01,
    stage: str = "rrf",
) -> RetrievedChunk:
    body = text if text is not None else f"Body text for {chunk_id}."
    chunk = Chunk(
        chunk_id=chunk_id,
        doc=doc or f"ragas/{chunk_id}.md",
        source="ragas",
        heading_path=heading,
        text=body,
        start_char=0,
        end_char=len(body),
        token_count=4,
    )
    return RetrievedChunk(chunk=chunk, score=score, source_stage=stage)


def test_rerank_by_scores_orders_descending_and_truncates_top_k() -> None:
    candidates = [
        _rc("c1", score=0.03),
        _rc("c2", score=0.02),
        _rc("c3", score=0.01),
    ]
    scores = [-1.5, 4.2, 0.7]

    reranked = rerank_by_scores(candidates, scores, top_k=2)

    assert [item.chunk.chunk_id for item in reranked] == ["c2", "c3"]
    assert [item.score for item in reranked] == pytest.approx([4.2, 0.7])
    assert all(item.source_stage == "rerank" for item in reranked)
    assert reranked[0].chunk.text == "Body text for c2."


def test_rerank_by_scores_preserves_input_order_on_exact_ties() -> None:
    # Input order represents upstream RRF ranking; exact score ties must keep it.
    candidates = [
        _rc("z_first_in_rrf", score=0.03),
        _rc("a_second_in_rrf", score=0.02),
        _rc("m_third_in_rrf", score=0.01),
    ]

    reranked = rerank_by_scores(candidates, [1.0, 1.0, 2.5])

    assert [item.chunk.chunk_id for item in reranked] == [
        "m_third_in_rrf",
        "z_first_in_rrf",
        "a_second_in_rrf",
    ]


def test_rerank_by_scores_handles_empty_and_mismatched_lengths() -> None:
    candidates = [_rc("c1"), _rc("c2")]

    assert rerank_by_scores([], []) == []
    assert rerank_by_scores(candidates, [0.5, 0.1], top_k=0) == []
    assert rerank_by_scores(candidates, [0.5, 0.1], top_k=-1) == []

    with pytest.raises(RuntimeError, match="scores"):
        rerank_by_scores(candidates, [0.5])


def test_fastembed_reranker_scores_index_text_and_respects_batch_size() -> None:
    calls: list[tuple[str, list[str], int]] = []

    class FakeCrossEncoder:
        def rerank(
            self,
            query: str,
            documents: Iterable[str],
            batch_size: int = 64,
        ) -> Iterable[float]:
            docs = list(documents)
            calls.append((query, docs, batch_size))
            return [2.0 if "SemanticSimilarity" in doc else -0.5 for doc in docs]

    reranker: Reranker = FastEmbedReranker(
        model_name="fake-bge-reranker",
        batch_size=16,
        encoder=FakeCrossEncoder(),
    )
    candidates = [
        _rc("other", heading="Metrics > Overview", text="Uses LLM judge."),
        _rc(
            "sem",
            heading="Metrics > SemanticSimilarity",
            text="Evaluates without an LLM judge.",
        ),
    ]

    result = reranker.rerank("How does SemanticSimilarity work?", candidates, top_k=1)

    assert len(calls) == 1
    query_sent, docs_sent, batch_sent = calls[0]
    assert query_sent == "How does SemanticSimilarity work?"
    assert batch_sent == 16
    assert docs_sent == [candidates[0].chunk.index_text(), candidates[1].chunk.index_text()]

    assert len(result) == 1
    assert result[0].chunk.chunk_id == "sem"
    assert result[0].chunk.text == "Evaluates without an LLM judge."
    assert result[0].score == pytest.approx(2.0)
    assert result[0].source_stage == "rerank"


def test_fastembed_reranker_handles_blank_query_and_empty_candidates() -> None:
    called = False

    class NeverCalledEncoder:
        def rerank(
            self,
            query: str,
            documents: Iterable[str],
            batch_size: int = 64,
        ) -> Iterable[float]:
            nonlocal called
            called = True
            return []

    reranker = FastEmbedReranker(
        model_name="fake-bge-reranker",
        batch_size=16,
        encoder=NeverCalledEncoder(),
    )
    candidates: Sequence[RetrievedChunk] = [_rc("c1")]

    assert reranker.rerank("   ", candidates, top_k=5) == []
    assert reranker.rerank("valid query", [], top_k=5) == []
    assert reranker.rerank("valid query", candidates, top_k=0) == []
    assert not called
