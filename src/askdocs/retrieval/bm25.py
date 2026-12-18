"""Disk-backed BM25 retrieval using bm25s (M2)."""

from __future__ import annotations

from pathlib import Path

import bm25s

from askdocs.ingest.chunking import Chunk
from askdocs.retrieval.fusion import RetrievedChunk


class BM25Retriever:
    """Sparse BM25 retriever loaded from a persisted bm25s index directory."""

    def __init__(self, index_dir: Path) -> None:
        if not index_dir.exists():
            raise FileNotFoundError(
                f"BM25 index directory not found: {index_dir}. Run `make ingest` first."
            )
        self._index_dir = index_dir
        self._retriever = bm25s.BM25.load(
            str(index_dir),
            load_corpus=True,
            show_progress=False,
        )
        corpus = self._retriever.corpus
        self._corpus_size = len(corpus) if corpus is not None else 0

    def retrieve(self, query: str, top_n: int) -> list[RetrievedChunk]:
        """Return up to top_n positive-scoring BM25 matches for query."""
        if not query.strip() or top_n <= 0 or self._corpus_size == 0:
            return []

        query_tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        if not query_tokens.ids or not query_tokens.ids[0]:
            return []

        k = min(top_n, self._corpus_size)
        docs, scores = self._retriever.retrieve(
            query_tokens,
            k=k,
            show_progress=False,
        )

        results: list[RetrievedChunk] = []
        for idx in range(min(k, len(scores[0]))):
            score = float(scores[0, idx])
            if score <= 0.0:
                continue
            record = docs[0, idx]
            chunk = Chunk.model_validate(record)
            results.append(RetrievedChunk(chunk=chunk, score=score, source_stage="bm25"))
        return results
