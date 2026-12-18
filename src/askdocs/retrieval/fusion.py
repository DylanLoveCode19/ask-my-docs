"""Reciprocal rank fusion (RRF) and shared retrieval interfaces (M2)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from askdocs.ingest.chunking import Chunk


class RetrievedChunk(BaseModel):
    """A retrieved chunk paired with its retrieval or fusion score."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float
    source_stage: str


class Retriever(Protocol):
    """Protocol implemented by BM25, dense, and test stub retrievers."""

    def retrieve(self, query: str, top_n: int) -> list[RetrievedChunk]:
        """Return up to top_n ranked chunks for query."""
        ...


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    *,
    k: int = 60,
    top_m: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked chunk lists using Reciprocal Rank Fusion (RRF).

    Score(d) = sum_{r} 1 / (k + rank_r(d)), with 1-based ranks.
    Repeated chunk_ids within a single input list are deduplicated (keeping best rank).
    Ties are broken deterministically by (best_rank, chunk_id).
    """
    if k <= 0:
        raise ValueError("RRF constant k must be positive")
    if top_m is not None and top_m <= 0:
        return []

    scores: dict[str, float] = {}
    best_ranks: dict[str, int] = {}
    chunks_by_id: dict[str, Chunk] = {}

    for ranked in ranked_lists:
        seen_in_list: set[str] = set()
        rank = 0
        for item in ranked:
            cid = item.chunk.chunk_id
            if cid in seen_in_list:
                continue
            seen_in_list.add(cid)
            rank += 1
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in best_ranks or rank < best_ranks[cid]:
                best_ranks[cid] = rank
            if cid not in chunks_by_id:
                chunks_by_id[cid] = item.chunk

    ordered_ids = sorted(
        scores,
        key=lambda cid: (-scores[cid], best_ranks[cid], cid),
    )
    if top_m is not None:
        ordered_ids = ordered_ids[:top_m]

    return [
        RetrievedChunk(
            chunk=chunks_by_id[cid],
            score=scores[cid],
            source_stage="rrf",
        )
        for cid in ordered_ids
    ]
