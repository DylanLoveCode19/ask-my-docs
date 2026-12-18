"""Offline unit tests for Qdrant dense and BM25s disk indexing."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
from collections.abc import Sequence
from pathlib import Path

import bm25s
import pytest
from qdrant_client import QdrantClient

from askdocs.config import (
    ChunkingConfig,
    CorpusSourceConfig,
    EvalConfig,
    IngestConfig,
    ModelConfig,
    RetrievalConfig,
    Settings,
)
from askdocs.ingest.indexer import IndexReport, run_ingestion
from askdocs.ingest.loaders import SyncReport


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent local developer .env files or shell vars from affecting unit tests."""
    for name in list(os.environ):
        if name.lower().split("__", maxsplit=1)[0] in Settings.model_fields:
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


class FakeEmbedder:
    """Deterministic offline embedder producing fixed-dimension unit vectors."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls: int = 0

    def _encode(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = [digest[i] / 255.0 + 0.01 for i in range(self.dim)]
        norm = sum(v * v for v in raw) ** 0.5
        return [v / norm for v in raw]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [self._encode(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


def _make_settings(tmp_path: Path) -> Settings:
    corpus_dir = tmp_path / "data" / "corpus"
    manifests_dir = corpus_dir / "manifests"
    lf_dir = corpus_dir / "langfuse"
    rg_dir = corpus_dir / "ragas"
    manifests_dir.mkdir(parents=True)
    lf_dir.mkdir(parents=True)
    rg_dir.mkdir(parents=True)

    (manifests_dir / "langfuse.txt").write_text("scores.mdx\n", encoding="utf-8")
    (manifests_dir / "ragas.txt").write_text("faithfulness.md\n", encoding="utf-8")

    (lf_dir / "scores.mdx").write_text(
        "# Scores\n\nScores attach numeric or categorical judgments to Langfuse traces.\n",
        encoding="utf-8",
    )
    (rg_dir / "faithfulness.md").write_text(
        "# Faithfulness\n\nFaithfulness measures factual consistency with retrieved context.\n",
        encoding="utf-8",
    )

    return Settings(
        models=ModelConfig(
            embedding="BAAI/bge-small-en-v1.5",
            reranker="BAAI/bge-reranker-base",
        ),
        chunking=ChunkingConfig(size_tokens=128, overlap_tokens=16),
        retrieval=RetrievalConfig(
            bm25_top_n=20,
            dense_top_n=20,
            fusion_top_m=20,
            top_k=5,
            rrf_k=60,
        ),
        ingest=IngestConfig(
            corpus_dir=str(corpus_dir),
            index_dir=str(tmp_path / "data" / "index"),
            qdrant_collection="askdocs_test_chunks",
            embedding_batch_size=2,
            qdrant_upsert_batch_size=2,
            sources=[
                CorpusSourceConfig(
                    name="langfuse",
                    repo="https://github.com/langfuse/langfuse-docs",
                    commit="1111111abcdef",
                    upstream_root="content/docs",
                    manifest=str(manifests_dir / "langfuse.txt"),
                    local_root=str(lf_dir),
                ),
                CorpusSourceConfig(
                    name="ragas",
                    repo="https://github.com/vibrantlabsai/ragas",
                    commit="2222222abcdef",
                    upstream_root="docs",
                    manifest=str(manifests_dir / "ragas.txt"),
                    local_root=str(rg_dir),
                ),
            ],
        ),
        llm_price_input_per_m=0.0,
        llm_price_output_per_m=0.0,
        eval=EvalConfig(golden_path="data/eval/golden.jsonl"),
    )


def test_run_ingestion_builds_qdrant_bm25_and_manifest(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    embedder = FakeEmbedder(dim=8)
    client = QdrantClient(":memory:")

    result = run_ingestion(settings, embedder=embedder, qdrant_client=client)

    assert isinstance(result, IndexReport)
    assert result.file_count == 2
    assert result.counts_by_source == {"langfuse": 1, "ragas": 1}
    assert result.chunk_count == 2
    assert result.vector_dim == 8
    assert result.qdrant_collection == "askdocs_test_chunks"
    assert embedder.calls >= 1

    # Verify Qdrant collection contents and payloads.
    info = client.get_collection("askdocs_test_chunks")
    assert info.points_count == 2
    points, _ = client.scroll("askdocs_test_chunks", limit=10, with_payload=True)
    docs_in_qdrant = {str(p.payload["doc"]) for p in points if p.payload is not None}
    assert docs_in_qdrant == {"langfuse/scores.mdx", "ragas/faithfulness.md"}
    for point in points:
        assert point.payload is not None
        for key in ("chunk_id", "doc", "source", "heading_path", "text", "start_char", "end_char"):
            assert key in point.payload

    # Verify BM25s index saved to disk is reloadable and searchable.
    retriever = bm25s.BM25.load(str(result.bm25_dir), load_corpus=True)
    query_tokens = bm25s.tokenize(["factual consistency faithfulness"], stopwords="en")
    hits, _scores = retriever.retrieve(query_tokens, k=1)
    top_hit = hits[0, 0]
    assert top_hit["doc"] == "ragas/faithfulness.md"
    assert "chunk_id" in top_hit

    # Verify manifest.json.
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["file_count"] == 2
    assert manifest["chunk_count"] == 2
    assert manifest["vector_dim"] == 8
    assert manifest["embedding_model"] == "BAAI/bge-small-en-v1.5"


def test_run_ingestion_rebuilds_cleanly_without_stale_chunks(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    embedder = FakeEmbedder(dim=8)
    client = QdrantClient(":memory:")

    first = run_ingestion(settings, embedder=embedder, qdrant_client=client)
    assert isinstance(first, IndexReport)
    assert first.chunk_count == 2

    # Shrink manifest to only langfuse.
    Path(settings.ingest.sources[1].manifest).write_text("", encoding="utf-8")
    second = run_ingestion(settings, embedder=embedder, qdrant_client=client)
    assert isinstance(second, IndexReport)
    assert second.file_count == 1
    assert second.chunk_count == 1

    info = client.get_collection("askdocs_test_chunks")
    assert info.points_count == 1


def test_run_ingestion_sync_only_skips_indexing(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    embedder = FakeEmbedder(dim=8)
    client = QdrantClient(":memory:")

    def _tar(entries: dict[str, str]) -> bytes:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for name, text in entries.items():
                raw = text.encode("utf-8")
                ti = tarfile.TarInfo(name=name)
                ti.size = len(raw)
                tar.addfile(ti, io.BytesIO(raw))
        return buf.getvalue()

    archives = {
        ("https://github.com/langfuse/langfuse-docs", "1111111abcdef"): _tar(
            {"lf/content/docs/scores.mdx": "# Scores\nUpdated.\n"}
        ),
        ("https://github.com/vibrantlabsai/ragas", "2222222abcdef"): _tar(
            {"rg/docs/faithfulness.md": "# Faithfulness\nUpdated.\n"}
        ),
    }

    result = run_ingestion(
        settings,
        sync=True,
        sync_only=True,
        embedder=embedder,
        qdrant_client=client,
        archive_fetcher=lambda repo, commit: archives[(repo, commit)],
    )

    assert isinstance(result, SyncReport)
    assert result.total_documents == 2
    assert embedder.calls == 0
    assert not client.collection_exists("askdocs_test_chunks")
