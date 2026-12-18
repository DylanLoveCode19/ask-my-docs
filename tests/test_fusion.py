"""Offline unit tests for Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import pytest

from askdocs.ingest.chunking import Chunk
from askdocs.retrieval.fusion import RetrievedChunk, reciprocal_rank_fusion


def _rc(chunk_id: str, score: float, stage: str = "bm25") -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        doc=f"langfuse/{chunk_id}.mdx",
        source="langfuse",
        heading_path="Heading",
        text=f"Body for {chunk_id}",
        start_char=0,
        end_char=10,
        token_count=3,
    )
    return RetrievedChunk(chunk=chunk, score=score, source_stage=stage)


def test_rrf_known_rankings_produce_known_fused_order_and_scores() -> None:
    """An item ranked #2 in both lists outranks an item ranked #1 in only one list."""
    bm25_list = [_rc("a", 10.0, "bm25"), _rc("b", 8.0, "bm25"), _rc("c", 5.0, "bm25")]
    dense_list = [_rc("d", 0.95, "dense"), _rc("b", 0.90, "dense"), _rc("a", 0.70, "dense")]

    fused = reciprocal_rank_fusion([bm25_list, dense_list], k=60)

    # Expected scores with k=60:
    # b: 1/62 + 1/62 = 2/62 = 0.032258...
    # a: 1/61 + 1/63 = 0.032266...  (wait: 1/61 + 1/63 = 124/3843 = 0.03226646 > 2/62 = 0.03225806!)
    # d: 1/61 = 0.016393...
    # c: 1/63 = 0.015873...
    assert [item.chunk.chunk_id for item in fused] == ["a", "b", "d", "c"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 63)
    assert fused[1].score == pytest.approx(1 / 62 + 1 / 62)
    assert fused[2].score == pytest.approx(1 / 61)
    assert fused[3].score == pytest.approx(1 / 63)
    assert all(item.source_stage == "rrf" for item in fused)


def test_rrf_consensus_beats_single_list_top_hit() -> None:
    """Consensus across lists (#2 + #2) beats a single-list #1 hit."""
    list_1 = [_rc("only_bm25", 9.0, "bm25"), _rc("shared", 7.0, "bm25")]
    list_2 = [_rc("only_dense", 0.99, "dense"), _rc("shared", 0.85, "dense")]

    fused = reciprocal_rank_fusion([list_1, list_2], k=60)

    assert fused[0].chunk.chunk_id == "shared"
    assert fused[0].score == pytest.approx(2 / 62)
    assert {fused[1].chunk.chunk_id, fused[2].chunk.chunk_id} == {"only_bm25", "only_dense"}


def test_rrf_respects_top_m_and_deduplicates_within_single_list() -> None:
    list_1 = [_rc("x", 10.0), _rc("x", 9.0), _rc("y", 5.0)]
    list_2 = [_rc("z", 0.9, "dense")]

    fused = reciprocal_rank_fusion([list_1, list_2], k=60, top_m=2)

    assert len(fused) == 2
    # x should only be counted once (at rank 1, not rank 1 + rank 2).
    scores_by_id = {item.chunk.chunk_id: item.score for item in fused}
    assert scores_by_id["x"] == pytest.approx(1 / 61)


def test_rrf_tie_breaking_is_deterministic() -> None:
    list_1 = [_rc("beta", 1.0, "bm25")]
    list_2 = [_rc("alpha", 1.0, "dense")]

    fused = reciprocal_rank_fusion([list_1, list_2], k=60)
    assert [item.chunk.chunk_id for item in fused] == ["alpha", "beta"]


def test_rrf_handles_empty_inputs_and_invalid_k() -> None:
    assert reciprocal_rank_fusion([], k=60) == []
    assert reciprocal_rank_fusion([[], []], k=60) == []

    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion([], k=0)
