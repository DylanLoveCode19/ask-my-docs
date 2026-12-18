"""Hybrid retrieval and reranking (M2-M3)."""

from askdocs.retrieval.bm25 import BM25Retriever
from askdocs.retrieval.dense import DenseRetriever
from askdocs.retrieval.fusion import RetrievedChunk, Retriever, reciprocal_rank_fusion
from askdocs.retrieval.pipeline import (
    RetrievalMode,
    RetrievalPipeline,
    RetrievalResult,
    build_retrieval_pipeline,
)
from askdocs.retrieval.rerank import (
    CrossEncoderBackend,
    FastEmbedReranker,
    Reranker,
    rerank_by_scores,
)

__all__ = [
    "BM25Retriever",
    "CrossEncoderBackend",
    "DenseRetriever",
    "FastEmbedReranker",
    "Reranker",
    "RetrievalMode",
    "RetrievalPipeline",
    "RetrievalResult",
    "RetrievedChunk",
    "Retriever",
    "build_retrieval_pipeline",
    "reciprocal_rank_fusion",
    "rerank_by_scores",
]
