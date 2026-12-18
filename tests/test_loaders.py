"""Offline unit tests for pinned corpus sync and document loading."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest

from askdocs.config import CorpusSourceConfig, IngestConfig
from askdocs.ingest.loaders import load_corpus, read_manifest, sync_corpus


def _make_tar_gz(files: dict[str, str]) -> bytes:
    """Build an in-memory gzipped tarball from path -> UTF-8 text pairs."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel_path, content in files.items():
            raw = content.encode("utf-8")
            info = tarfile.TarInfo(name=rel_path)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


def _make_ingest_config(tmp_path: Path) -> IngestConfig:
    corpus_dir = tmp_path / "data" / "corpus"
    manifests_dir = corpus_dir / "manifests"
    manifests_dir.mkdir(parents=True)
    (manifests_dir / "langfuse.txt").write_text(
        "evaluation/core.mdx\nindex.mdx\n",
        encoding="utf-8",
    )
    (manifests_dir / "ragas.txt").write_text(
        "metrics/faithfulness.md\n",
        encoding="utf-8",
    )
    return IngestConfig(
        corpus_dir=str(corpus_dir),
        index_dir=str(tmp_path / "data" / "index"),
        qdrant_collection="test_chunks",
        embedding_batch_size=8,
        qdrant_upsert_batch_size=8,
        sources=[
            CorpusSourceConfig(
                name="langfuse",
                repo="https://github.com/langfuse/langfuse-docs",
                commit="1111111abcdef",
                upstream_root="content/docs",
                manifest=str(manifests_dir / "langfuse.txt"),
                local_root=str(corpus_dir / "langfuse"),
            ),
            CorpusSourceConfig(
                name="ragas",
                repo="https://github.com/vibrantlabsai/ragas",
                commit="2222222abcdef",
                upstream_root="docs",
                manifest=str(manifests_dir / "ragas.txt"),
                local_root=str(corpus_dir / "ragas"),
            ),
        ],
    )


def test_read_manifest_sorts_deduplicates_and_rejects_traversal(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("\n b.md \na.md\nb.md\n# comment\n", encoding="utf-8")
    assert read_manifest(manifest) == ["a.md", "b.md"]

    bad_manifest = tmp_path / "bad.txt"
    bad_manifest.write_text("../escape.md\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe"):
        read_manifest(bad_manifest)


def test_sync_corpus_extracts_manifest_files_prunes_stale_and_writes_sources_md(
    tmp_path: Path,
) -> None:
    config = _make_ingest_config(tmp_path)
    stale_file = Path(config.sources[0].local_root) / "stale.mdx"
    stale_file.parent.mkdir(parents=True)
    stale_file.write_text("obsolete", encoding="utf-8")

    archives = {
        ("https://github.com/langfuse/langfuse-docs", "1111111abcdef"): _make_tar_gz(
            {
                "langfuse-docs-1111111/content/docs/index.mdx": "---\ntitle: Home\n---\n# Home\n",
                "langfuse-docs-1111111/content/docs/evaluation/core.mdx": "# Core\nScores.\n",
                "langfuse-docs-1111111/content/docs/ignored.mdx": "do not extract",
            }
        ),
        ("https://github.com/vibrantlabsai/ragas", "2222222abcdef"): _make_tar_gz(
            {
                "ragas-2222222/docs/metrics/faithfulness.md": "## Faithfulness\nDetails.\n",
            }
        ),
    }

    report = sync_corpus(config, fetcher=lambda repo, commit: archives[(repo, commit)])

    assert report.total_documents == 3
    assert report.counts_by_source == {"langfuse": 2, "ragas": 1}
    assert not stale_file.exists()
    assert not (Path(config.sources[0].local_root) / "ignored.mdx").exists()
    assert (Path(config.sources[0].local_root) / "evaluation/core.mdx").exists()
    assert (Path(config.sources[1].local_root) / "metrics/faithfulness.md").exists()

    sources_md = (Path(config.corpus_dir) / "SOURCES.md").read_text(encoding="utf-8")
    assert "https://github.com/langfuse/langfuse-docs" in sources_md
    assert "1111111abcdef" in sources_md
    assert "https://github.com/vibrantlabsai/ragas" in sources_md
    assert "2222222abcdef" in sources_md
    assert "Total documents: 3" in sources_md


def test_sync_corpus_fails_when_manifest_entry_missing(tmp_path: Path) -> None:
    config = _make_ingest_config(tmp_path)
    incomplete_archive = _make_tar_gz(
        {"langfuse-docs-1111111/content/docs/index.mdx": "# Home\n"}
    )

    with pytest.raises(FileNotFoundError, match="evaluation/core.mdx"):
        sync_corpus(config, fetcher=lambda _repo, _commit: incomplete_archive)


def test_load_corpus_returns_deterministic_documents_and_titles(tmp_path: Path) -> None:
    config = _make_ingest_config(tmp_path)
    lf_root = Path(config.sources[0].local_root)
    (lf_root / "evaluation").mkdir(parents=True)
    (lf_root / "index.mdx").write_text(
        "---\ntitle: Langfuse Home\n---\n\nWelcome.\n", encoding="utf-8"
    )
    (lf_root / "evaluation" / "core.mdx").write_text(
        "# Core Concepts\n\nEvaluation overview.\n", encoding="utf-8"
    )
    ragas_root = Path(config.sources[1].local_root)
    (ragas_root / "metrics").mkdir(parents=True)
    (ragas_root / "metrics" / "faithfulness.md").write_text(
        "No heading here, just content.\n", encoding="utf-8"
    )

    docs = load_corpus(config)

    assert [d.doc for d in docs] == [
        "langfuse/evaluation/core.mdx",
        "langfuse/index.mdx",
        "ragas/metrics/faithfulness.md",
    ]
    assert [d.source for d in docs] == ["langfuse", "langfuse", "ragas"]
    assert [d.title for d in docs] == ["Core Concepts", "Langfuse Home", "faithfulness"]


def test_load_corpus_raises_clear_error_when_files_missing(tmp_path: Path) -> None:
    config = _make_ingest_config(tmp_path)
    with pytest.raises(FileNotFoundError, match="--sync"):
        load_corpus(config)
