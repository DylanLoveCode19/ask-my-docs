"""Dense (Qdrant) and sparse (BM25s) index construction (M1)."""

from __future__ import annotations

import json
import shutil
import time
import uuid
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import bm25s
from fastembed import TextEmbedding
from pydantic import BaseModel, ConfigDict
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from askdocs.config import Settings
from askdocs.ingest.chunking import Chunk, chunk_documents
from askdocs.ingest.loaders import ArchiveFetcher, SyncReport, load_corpus, sync_corpus


class Embedder(Protocol):
    """Protocol for dense text embedding models (swappable in tests)."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of document texts into dense float vectors."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string into a dense float vector."""
        ...


class FastEmbedder:
    """Local ONNX embedder backed by fastembed."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document texts with the configured local fastembed model."""
        if not texts:
            return []
        vectors = self._model.embed(list(texts))
        return [[float(val) for val in vec.tolist()] for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query string using the model's query prompt formatting."""
        first = next(iter(self._model.query_embed(text)))
        return [float(val) for val in first.tolist()]


class IndexReport(BaseModel):
    """Summary returned after building dense and BM25 indexes."""

    model_config = ConfigDict(frozen=True)

    file_count: int
    counts_by_source: dict[str, int]
    chunk_count: int
    min_tokens: int
    median_tokens: int
    max_tokens: int
    vector_dim: int
    qdrant_collection: str
    bm25_dir: Path
    manifest_path: Path
    elapsed_ms: int


def chunk_point_id(chunk_id: str) -> str:
    """Map a short stable chunk_id to a deterministic Qdrant UUID point id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def index_dense(
    chunks: Sequence[Chunk],
    embedder: Embedder,
    client: QdrantClient,
    collection_name: str,
    embedding_batch_size: int,
    upsert_batch_size: int,
) -> int:
    """Embed chunks in batches, recreate the Qdrant collection, and upsert vectors."""
    if not chunks:
        raise ValueError("Cannot build dense index from an empty chunk list")

    vectors: list[list[float]] = []
    texts = [chunk.index_text() for chunk in chunks]
    for start in range(0, len(texts), embedding_batch_size):
        batch = texts[start : start + embedding_batch_size]
        vectors.extend(embedder.embed_documents(batch))

    if len(vectors) != len(chunks):
        raise RuntimeError(
            f"Embedder returned {len(vectors)} vectors for {len(chunks)} chunks"
        )

    vector_dim = len(vectors[0])
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=chunk_point_id(chunk.chunk_id),
            vector=vector,
            payload=chunk.model_dump(),
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    for start in range(0, len(points), upsert_batch_size):
        client.upsert(
            collection_name=collection_name,
            points=points[start : start + upsert_batch_size],
            wait=True,
        )
    return vector_dim


def index_bm25(chunks: Sequence[Chunk], bm25_dir: Path) -> Path:
    """Build a BM25s index over chunks and persist index + chunk corpus to disk."""
    if not chunks:
        raise ValueError("Cannot build BM25 index from an empty chunk list")

    texts = [chunk.index_text() for chunk in chunks]
    corpus_tokens = bm25s.tokenize(texts, stopwords="en", show_progress=False)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=False)

    if bm25_dir.exists():
        shutil.rmtree(bm25_dir)
    bm25_dir.mkdir(parents=True, exist_ok=True)
    retriever.save(
        str(bm25_dir),
        corpus=[chunk.model_dump() for chunk in chunks],
        show_progress=False,
    )
    return bm25_dir


def _token_stats(chunks: Sequence[Chunk]) -> tuple[int, int, int]:
    """Return (min_tokens, median_tokens, max_tokens) for a non-empty chunk list."""
    counts = sorted(chunk.token_count for chunk in chunks)
    return counts[0], counts[len(counts) // 2], counts[-1]


def run_ingestion(
    settings: Settings,
    *,
    sync: bool = False,
    sync_only: bool = False,
    embedder: Embedder | None = None,
    qdrant_client: QdrantClient | None = None,
    archive_fetcher: ArchiveFetcher | None = None,
) -> IndexReport | SyncReport:
    """Run optional corpus sync followed by loading, chunking, and dual indexing."""
    if sync or sync_only:
        sync_report = sync_corpus(settings.ingest, fetcher=archive_fetcher)
        if sync_only:
            return sync_report

    started = time.perf_counter()
    documents = load_corpus(settings.ingest)
    chunks = chunk_documents(documents, settings.chunking)

    active_embedder = embedder or FastEmbedder(settings.models.embedding)
    owns_client = qdrant_client is None
    active_client = qdrant_client or QdrantClient(url=settings.qdrant_url)

    try:
        vector_dim = index_dense(
            chunks=chunks,
            embedder=active_embedder,
            client=active_client,
            collection_name=settings.ingest.qdrant_collection,
            embedding_batch_size=settings.ingest.embedding_batch_size,
            upsert_batch_size=settings.ingest.qdrant_upsert_batch_size,
        )
    finally:
        if owns_client:
            active_client.close()

    index_dir = Path(settings.ingest.index_dir)
    bm25_dir = index_bm25(chunks=chunks, bm25_dir=index_dir / "bm25")

    counts_by_source = dict(sorted(Counter(doc.source for doc in documents).items()))
    min_tokens, median_tokens, max_tokens = _token_stats(chunks)
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    manifest_path = index_dir / "manifest.json"
    manifest_payload = {
        "indexed_at_utc": datetime.now(UTC).isoformat(),
        "embedding_model": settings.models.embedding,
        "chunk_size_tokens": settings.chunking.size_tokens,
        "chunk_overlap_tokens": settings.chunking.overlap_tokens,
        "file_count": len(documents),
        "counts_by_source": counts_by_source,
        "chunk_count": len(chunks),
        "min_tokens": min_tokens,
        "median_tokens": median_tokens,
        "max_tokens": max_tokens,
        "vector_dim": vector_dim,
        "qdrant_collection": settings.ingest.qdrant_collection,
        "bm25_dir": bm25_dir.as_posix(),
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    return IndexReport(
        file_count=len(documents),
        counts_by_source=counts_by_source,
        chunk_count=len(chunks),
        min_tokens=min_tokens,
        median_tokens=median_tokens,
        max_tokens=max_tokens,
        vector_dim=vector_dim,
        qdrant_collection=settings.ingest.qdrant_collection,
        bm25_dir=bm25_dir,
        manifest_path=manifest_path,
        elapsed_ms=elapsed_ms,
    )
