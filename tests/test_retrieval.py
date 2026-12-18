"""Offline unit tests for BM25 retriever, dense retriever, and hybrid pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from askdocs.config import ChunkingConfig, RetrievalConfig
from askdocs.ingest.chunking import chunk_documents
from askdocs.ingest.indexer import index_bm25, index_dense
from askdocs.ingest.loaders import Document
from askdocs.retrieval.bm25 import BM25Retriever
from askdocs.retrieval.dense import DenseRetriever
from askdocs.retrieval.fusion import RetrievedChunk
from askdocs.retrieval.pipeline import RetrievalPipeline


class KeywordEmbedder:
    """Offline bag-of-concepts embedder for deterministic dense retrieval tests."""

    _TOPICS = (
        ("cache", "ttl", "stale", "revalidate"),
        ("faithfulness", "claims", "hallucination", "context"),
        ("sampling", "sample_rate", "drop", "traces"),
        ("masking", "redact", "mask_otel_spans", "sensitive"),
    )

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [float(sum(lowered.count(tok) for tok in group)) for group in self._TOPICS]
        if all(v == 0.0 for v in vec):
            vec = [0.1] * len(self._TOPICS)
        norm = sum(v * v for v in vec) ** 0.5
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


def _sample_documents() -> list[Document]:
    return [
        Document(
            doc="langfuse/caching.mdx",
            source="langfuse",
            title="Caching",
            content="# Caching\n\nDefault cache TTL is 60 seconds and stale prompts revalidate.\n",
        ),
        Document(
            doc="ragas/faithfulness.md",
            source="ragas",
            title="Faithfulness",
            content="# Faithfulness\n\nFaithfulness verifies claims against retrieved context.\n",
        ),
        Document(
            doc="langfuse/sampling.mdx",
            source="langfuse",
            title="Sampling",
            content="# Sampling\n\nSet LANGFUSE_SAMPLE_RATE to sample traces client-side.\n",
        ),
        Document(
            doc="langfuse/masking.mdx",
            source="langfuse",
            title="Masking",
            content="# Masking\n\nUse mask_otel_spans to redact sensitive attributes.\n",
        ),
    ]


def _build_offline_retrievers(tmp_path: Path) -> tuple[BM25Retriever, DenseRetriever]:
    docs = _sample_documents()
    chunks = chunk_documents(docs, ChunkingConfig(size_tokens=128, overlap_tokens=16))

    bm25_dir = index_bm25(chunks, tmp_path / "bm25")
    client = QdrantClient(":memory:")
    embedder = KeywordEmbedder()
    index_dense(
        chunks=chunks,
        embedder=embedder,
        client=client,
        collection_name="test_chunks",
        embedding_batch_size=8,
        upsert_batch_size=8,
    )

    return (
        BM25Retriever(bm25_dir),
        DenseRetriever(embedder=embedder, client=client, collection_name="test_chunks"),
    )


def test_bm25_retriever_returns_ranked_matches_and_filters_zero_scores(tmp_path: Path) -> None:
    bm25, _dense = _build_offline_retrievers(tmp_path)

    hits = bm25.retrieve("LANGFUSE_SAMPLE_RATE client-side", top_n=10)
    assert len(hits) >= 1
    assert hits[0].chunk.doc == "langfuse/sampling.mdx"
    assert hits[0].source_stage == "bm25"
    assert all(hit.score > 0.0 for hit in hits)

    # Zero-match query should return no bogus 0-score chunks.
    assert bm25.retrieve("kubernetes helm terraform", top_n=5) == []
    # Blank or stopword-only query returns empty.
    assert bm25.retrieve("   ", top_n=5) == []
    assert bm25.retrieve("the and or", top_n=5) == []


def test_bm25_retriever_missing_index_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make ingest"):
        BM25Retriever(tmp_path / "nonexistent")


def test_dense_retriever_returns_scored_chunks(tmp_path: Path) -> None:
    _bm25, dense = _build_offline_retrievers(tmp_path)

    hits = dense.retrieve("verify hallucination claims against context", top_n=2)
    assert len(hits) == 2
    assert hits[0].chunk.doc == "ragas/faithfulness.md"
    assert hits[0].source_stage == "dense"
    assert dense.retrieve("", top_n=5) == []


def test_retrieval_pipeline_modes_and_hybrid_fusion(tmp_path: Path) -> None:
    bm25, dense = _build_offline_retrievers(tmp_path)
    config = RetrievalConfig(
        bm25_top_n=4,
        dense_top_n=4,
        fusion_top_m=4,
        top_k=2,
        rrf_k=60,
    )
    pipeline = RetrievalPipeline(bm25_retriever=bm25, dense_retriever=dense, config=config)

    bm25_res = pipeline.retrieve("cache TTL stale prompts", mode="bm25")
    assert bm25_res.mode == "bm25"
    assert bm25_res.chunks[0].chunk.doc == "langfuse/caching.mdx"
    assert bm25_res.dense_ms == 0.0

    dense_res = pipeline.retrieve("redact sensitive attributes", mode="dense")
    assert dense_res.mode == "dense"
    assert dense_res.chunks[0].chunk.doc == "langfuse/masking.mdx"
    assert dense_res.bm25_ms == 0.0

    hybrid_res = pipeline.retrieve("cache TTL stale prompts", mode="hybrid")
    assert hybrid_res.mode == "hybrid"
    assert len(hybrid_res.chunks) == 2
    assert hybrid_res.chunks[0].chunk.doc == "langfuse/caching.mdx"
    assert hybrid_res.chunks[0].source_stage == "rrf"
    assert hybrid_res.total_ms >= 0.0


def test_hybrid_combines_complementary_retrievers() -> None:
    """Verify hybrid surfaces consensus items when each retriever misses the other's top pick."""
    docs = _sample_documents()
    chunks = chunk_documents(docs, ChunkingConfig(size_tokens=128, overlap_tokens=16))

    class StubRetriever:
        def __init__(self, results: list[RetrievedChunk]) -> None:
            self._results = results

        def retrieve(self, query: str, top_n: int) -> list[RetrievedChunk]:
            return self._results[:top_n]

    bm25_stub = StubRetriever(
        [
            RetrievedChunk(chunk=chunks[0], score=9.0, source_stage="bm25"),
            RetrievedChunk(chunk=chunks[2], score=6.0, source_stage="bm25"),
        ]
    )
    dense_stub = StubRetriever(
        [
            RetrievedChunk(chunk=chunks[1], score=0.95, source_stage="dense"),
            RetrievedChunk(chunk=chunks[2], score=0.80, source_stage="dense"),
        ]
    )
    pipeline = RetrievalPipeline(
        bm25_retriever=bm25_stub,
        dense_retriever=dense_stub,
        config=RetrievalConfig(bm25_top_n=5, dense_top_n=5, fusion_top_m=5, top_k=1, rrf_k=60),
    )

    result = pipeline.retrieve("any query", mode="hybrid")
    assert [c.chunk.doc for c in result.chunks] == ["langfuse/sampling.mdx"]
    assert result.rerank_ms == 0.0


def test_hybrid_rerank_promotes_candidate_from_fusion_pool() -> None:
    """Reranker receives fusion_top_m RRF candidates and promotes a deep match into top_k."""
    docs = _sample_documents()
    chunks = chunk_documents(docs, ChunkingConfig(size_tokens=128, overlap_tokens=16))

    class StubRetriever:
        def __init__(self, results: list[RetrievedChunk]) -> None:
            self._results = results

        def retrieve(self, query: str, top_n: int) -> list[RetrievedChunk]:
            return self._results[:top_n]

    seen_candidate_counts: list[int] = []

    class FakeReranker:
        def rerank(
            self,
            query: str,
            candidates: Sequence[RetrievedChunk],
            *,
            top_k: int | None = None,
        ) -> list[RetrievedChunk]:
            seen_candidate_counts.append(len(candidates))
            scored = [
                RetrievedChunk(
                    chunk=item.chunk,
                    score=10.0 if item.chunk.doc == "langfuse/masking.mdx" else 0.1,
                    source_stage="rerank",
                )
                for item in candidates
            ]
            scored.sort(key=lambda item: -item.score)
            return scored if top_k is None else scored[:top_k]

    # Put masking.mdx at the bottom of RRF (rank #4), outside top_k=1.
    bm25_stub = StubRetriever(
        [
            RetrievedChunk(chunk=chunks[0], score=9.0, source_stage="bm25"),
            RetrievedChunk(chunk=chunks[1], score=8.0, source_stage="bm25"),
            RetrievedChunk(chunk=chunks[2], score=7.0, source_stage="bm25"),
            RetrievedChunk(chunk=chunks[3], score=1.0, source_stage="bm25"),
        ]
    )
    dense_stub = StubRetriever(
        [
            RetrievedChunk(chunk=chunks[0], score=0.95, source_stage="dense"),
            RetrievedChunk(chunk=chunks[1], score=0.90, source_stage="dense"),
            RetrievedChunk(chunk=chunks[2], score=0.85, source_stage="dense"),
        ]
    )

    pipeline = RetrievalPipeline(
        bm25_retriever=bm25_stub,
        dense_retriever=dense_stub,
        config=RetrievalConfig(bm25_top_n=4, dense_top_n=4, fusion_top_m=4, top_k=1, rrf_k=60),
        reranker=FakeReranker(),
    )

    hybrid_res = pipeline.retrieve("redact sensitive attributes", mode="hybrid")
    assert [c.chunk.doc for c in hybrid_res.chunks] == ["langfuse/caching.mdx"]
    assert hybrid_res.rerank_ms == 0.0
    assert seen_candidate_counts == []

    rerank_res = pipeline.retrieve("redact sensitive attributes", mode="hybrid+rerank")
    assert rerank_res.mode == "hybrid+rerank"
    assert seen_candidate_counts == [4]
    assert [c.chunk.doc for c in rerank_res.chunks] == ["langfuse/masking.mdx"]
    assert rerank_res.chunks[0].source_stage == "rerank"
    assert rerank_res.rerank_ms >= 0.0
    assert rerank_res.total_ms >= 0.0


def test_hybrid_rerank_without_reranker_raises_clear_error() -> None:
    docs = _sample_documents()
    chunks = chunk_documents(docs, ChunkingConfig(size_tokens=128, overlap_tokens=16))

    class StubRetriever:
        def retrieve(self, query: str, top_n: int) -> list[RetrievedChunk]:
            return [RetrievedChunk(chunk=chunks[0], score=1.0, source_stage="bm25")][:top_n]

    pipeline = RetrievalPipeline(
        bm25_retriever=StubRetriever(),
        dense_retriever=StubRetriever(),
        config=RetrievalConfig(bm25_top_n=5, dense_top_n=5, fusion_top_m=5, top_k=1, rrf_k=60),
    )

    with pytest.raises(ValueError, match="Reranker"):
        pipeline.retrieve("any query", mode="hybrid+rerank")
