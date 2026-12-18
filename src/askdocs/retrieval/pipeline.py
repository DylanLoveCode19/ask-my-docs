"""Hybrid retrieval pipeline composition (M2-M3)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict
from qdrant_client import QdrantClient

from askdocs.config import RetrievalConfig, Settings
from askdocs.ingest.indexer import Embedder, FastEmbedder
from askdocs.retrieval.bm25 import BM25Retriever
from askdocs.retrieval.dense import DenseRetriever
from askdocs.retrieval.fusion import RetrievedChunk, Retriever, reciprocal_rank_fusion
from askdocs.retrieval.rerank import FastEmbedReranker, Reranker

RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid+rerank"]


class RetrievalResult(BaseModel):
    """Ranked retrieval output along with per-stage latencies in milliseconds."""

    model_config = ConfigDict(frozen=True)

    mode: RetrievalMode
    chunks: list[RetrievedChunk]
    bm25_ms: float
    dense_ms: float
    fuse_ms: float
    rerank_ms: float = 0.0
    total_ms: float


class RetrievalPipeline:
    """Coordinates BM25, dense, RRF-fused hybrid, and cross-encoder reranked retrieval."""

    def __init__(
        self,
        bm25_retriever: Retriever,
        dense_retriever: Retriever,
        config: RetrievalConfig,
        *,
        reranker: Reranker | None = None,
    ) -> None:
        self._bm25 = bm25_retriever
        self._dense = dense_retriever
        self._config = config
        self._reranker = reranker

    @property
    def has_reranker(self) -> bool:
        """Return True when a cross-encoder reranker is configured."""
        return self._reranker is not None

    def _timed_retrieve(
        self, retriever: Retriever, query: str, top_n: int
    ) -> tuple[list[RetrievedChunk], float]:
        started = time.perf_counter()
        hits = retriever.retrieve(query, top_n=top_n)
        return hits, (time.perf_counter() - started) * 1000.0

    def _run_hybrid_fusion(
        self, query: str, effective_k: int
    ) -> tuple[list[RetrievedChunk], float, float, float]:
        bm25_n = max(self._config.bm25_top_n, effective_k)
        dense_n = max(self._config.dense_top_n, effective_k)
        with ThreadPoolExecutor(max_workers=2) as pool:
            bm25_future = pool.submit(self._timed_retrieve, self._bm25, query, bm25_n)
            dense_future = pool.submit(self._timed_retrieve, self._dense, query, dense_n)
            bm25_hits, bm25_ms = bm25_future.result()
            dense_hits, dense_ms = dense_future.result()

        fuse_start = time.perf_counter()
        fusion_m = max(self._config.fusion_top_m, effective_k)
        fused = reciprocal_rank_fusion(
            [bm25_hits, dense_hits],
            k=self._config.rrf_k,
            top_m=fusion_m,
        )
        fuse_ms = (time.perf_counter() - fuse_start) * 1000.0
        return fused, bm25_ms, dense_ms, fuse_ms

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int | None = None,
    ) -> RetrievalResult:
        """Retrieve ranked chunks using bm25, dense, hybrid (RRF), or hybrid+rerank."""
        effective_k = top_k if top_k is not None else self._config.top_k
        if effective_k <= 0:
            raise ValueError("top_k must be positive")
        total_start = time.perf_counter()

        if mode == "bm25":
            hits, bm25_ms = self._timed_retrieve(self._bm25, query, effective_k)
            total_ms = (time.perf_counter() - total_start) * 1000.0
            return RetrievalResult(
                mode=mode,
                chunks=hits[:effective_k],
                bm25_ms=bm25_ms,
                dense_ms=0.0,
                fuse_ms=0.0,
                rerank_ms=0.0,
                total_ms=total_ms,
            )

        if mode == "dense":
            hits, dense_ms = self._timed_retrieve(self._dense, query, effective_k)
            total_ms = (time.perf_counter() - total_start) * 1000.0
            return RetrievalResult(
                mode=mode,
                chunks=hits[:effective_k],
                bm25_ms=0.0,
                dense_ms=dense_ms,
                fuse_ms=0.0,
                rerank_ms=0.0,
                total_ms=total_ms,
            )

        if mode == "hybrid+rerank" and self._reranker is None:
            raise ValueError("Reranker is required for mode='hybrid+rerank'")

        fused, bm25_ms, dense_ms, fuse_ms = self._run_hybrid_fusion(query, effective_k)
        if mode == "hybrid":
            total_ms = (time.perf_counter() - total_start) * 1000.0
            return RetrievalResult(
                mode=mode,
                chunks=fused[:effective_k],
                bm25_ms=bm25_ms,
                dense_ms=dense_ms,
                fuse_ms=fuse_ms,
                rerank_ms=0.0,
                total_ms=total_ms,
            )

        assert self._reranker is not None
        rerank_start = time.perf_counter()
        reranked = self._reranker.rerank(query, fused, top_k=effective_k)
        rerank_ms = (time.perf_counter() - rerank_start) * 1000.0
        total_ms = (time.perf_counter() - total_start) * 1000.0

        return RetrievalResult(
            mode=mode,
            chunks=reranked[:effective_k],
            bm25_ms=bm25_ms,
            dense_ms=dense_ms,
            fuse_ms=fuse_ms,
            rerank_ms=rerank_ms,
            total_ms=total_ms,
        )


def build_retrieval_pipeline(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    qdrant_client: QdrantClient | None = None,
    reranker: Reranker | None = None,
    enable_reranker: bool = True,
) -> tuple[RetrievalPipeline, QdrantClient | None]:
    """Construct a RetrievalPipeline from runtime Settings.

    Returns (pipeline, owned_qdrant_client) so callers can close owned clients cleanly.
    """
    bm25_dir = Path(settings.ingest.index_dir) / "bm25"
    bm25_retriever = BM25Retriever(bm25_dir)
    active_embedder = embedder or FastEmbedder(settings.models.embedding)
    owned_client: QdrantClient | None = None
    active_client = qdrant_client
    if active_client is None:
        owned_client = QdrantClient(url=settings.qdrant_url)
        active_client = owned_client
    dense_retriever = DenseRetriever(
        embedder=active_embedder,
        client=active_client,
        collection_name=settings.ingest.qdrant_collection,
    )
    active_reranker = reranker
    if active_reranker is None and enable_reranker:
        active_reranker = FastEmbedReranker(
            settings.models.reranker,
            batch_size=settings.retrieval.rerank_batch_size,
        )
    pipeline = RetrievalPipeline(
        bm25_retriever=bm25_retriever,
        dense_retriever=dense_retriever,
        config=settings.retrieval,
        reranker=active_reranker,
    )
    return pipeline, owned_client
