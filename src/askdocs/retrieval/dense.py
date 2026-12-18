"""Qdrant dense vector retrieval (M2)."""

from __future__ import annotations

from qdrant_client import QdrantClient

from askdocs.ingest.chunking import Chunk
from askdocs.ingest.indexer import Embedder
from askdocs.retrieval.fusion import RetrievedChunk


class DenseRetriever:
    """Dense vector retriever backed by an Embedder and Qdrant collection."""

    def __init__(
        self,
        embedder: Embedder,
        client: QdrantClient,
        collection_name: str,
    ) -> None:
        self._embedder = embedder
        self._client = client
        self._collection_name = collection_name

    def retrieve(self, query: str, top_n: int) -> list[RetrievedChunk]:
        """Embed query and return up to top_n nearest chunks from Qdrant."""
        if not query.strip() or top_n <= 0:
            return []

        query_vector = self._embedder.embed_query(query)
        response = self._client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            limit=top_n,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for point in response.points:
            if point.payload is None:
                continue
            chunk = Chunk.model_validate(point.payload)
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=float(point.score),
                    source_stage="dense",
                )
            )
        return results
