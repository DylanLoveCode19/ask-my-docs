"""Corpus loading, chunking, and indexing (M1)."""

from askdocs.ingest.chunking import (
    Chunk,
    chunk_document,
    chunk_documents,
    count_tokens,
    make_chunk_id,
    split_markdown_sections,
    tokenize_with_spans,
)
from askdocs.ingest.indexer import (
    Embedder,
    FastEmbedder,
    IndexReport,
    chunk_point_id,
    index_bm25,
    index_dense,
    run_ingestion,
)
from askdocs.ingest.loaders import (
    Document,
    SyncReport,
    load_corpus,
    load_documents_from_dir,
    read_manifest,
    sync_corpus,
)

__all__ = [
    "Chunk",
    "Document",
    "Embedder",
    "FastEmbedder",
    "IndexReport",
    "SyncReport",
    "chunk_document",
    "chunk_documents",
    "chunk_point_id",
    "count_tokens",
    "index_bm25",
    "index_dense",
    "load_corpus",
    "load_documents_from_dir",
    "make_chunk_id",
    "read_manifest",
    "run_ingestion",
    "split_markdown_sections",
    "sync_corpus",
    "tokenize_with_spans",
]
