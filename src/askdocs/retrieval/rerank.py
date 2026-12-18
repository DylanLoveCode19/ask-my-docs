"""Local cross-encoder reranking (M3)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder

from askdocs.retrieval.fusion import RetrievedChunk


class CrossEncoderBackend(Protocol):
    """Low-level scoring interface implemented by fastembed's TextCrossEncoder."""

    def rerank(
        self,
        query: str,
        documents: Iterable[str],
        batch_size: int = 64,
    ) -> Iterable[float]:
        """Return one relevance score per document in the same order as documents."""
        ...


class Reranker(Protocol):
    """Protocol for cross-encoder rerankers (swappable with fakes in tests)."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Score and reorder candidate chunks by relevance to query."""
        ...


def rerank_by_scores(
    candidates: Sequence[RetrievedChunk],
    scores: Sequence[float],
    *,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Reorder candidates descending by cross-encoder score with deterministic tie-breaking.

    Ties preserve the incoming candidate order (typically upstream RRF rank) and
    fall back to chunk_id. Returned chunks keep their verbatim Chunk payload and
    carry source_stage='rerank'.
    """
    if len(scores) != len(candidates):
        raise RuntimeError(
            f"Reranker returned {len(scores)} scores for {len(candidates)} candidates"
        )
    if not candidates or (top_k is not None and top_k <= 0):
        return []

    indexed = list(enumerate(zip(candidates, scores, strict=True)))
    indexed.sort(key=lambda entry: (-float(entry[1][1]), entry[0], entry[1][0].chunk.chunk_id))
    if top_k is not None:
        indexed = indexed[:top_k]

    return [
        RetrievedChunk(
            chunk=candidate.chunk,
            score=float(score),
            source_stage="rerank",
        )
        for _, (candidate, score) in indexed
    ]


class FastEmbedReranker:
    """Local ONNX cross-encoder reranker backed by fastembed TextCrossEncoder."""

    def __init__(
        self,
        model_name: str,
        *,
        batch_size: int = 32,
        encoder: CrossEncoderBackend | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("rerank batch_size must be positive")
        self._model_name = model_name
        self._batch_size = batch_size
        self._encoder: CrossEncoderBackend = (
            encoder if encoder is not None else TextCrossEncoder(model_name=model_name)
        )

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Score candidates with the cross-encoder over heading + text and return top_k."""
        if not query.strip() or not candidates or (top_k is not None and top_k <= 0):
            return []

        documents = [candidate.chunk.index_text() for candidate in candidates]
        raw_scores = [
            float(score)
            for score in self._encoder.rerank(query, documents, batch_size=self._batch_size)
        ]
        return rerank_by_scores(candidates, raw_scores, top_k=top_k)
