"""Offline unit tests for heading-aware chunking, overlap, and stable chunk IDs."""

from __future__ import annotations

import os
from pathlib import Path
from shutil import copyfile

import pytest

from askdocs.config import ChunkingConfig, Settings
from askdocs.ingest.chunking import (
    chunk_document,
    chunk_documents,
    count_tokens,
    tokenize_with_spans,
)
from askdocs.ingest.loaders import Document, load_corpus

ROOT = Path(__file__).resolve().parents[1]


def _make_doc(
    content: str,
    doc: str = "langfuse/evaluation/sample.mdx",
    source: str = "langfuse",
    title: str = "Sample",
) -> Document:
    return Document(doc=doc, source=source, title=title, content=content)


def test_heading_hierarchy_and_custom_anchor_stripping() -> None:
    content = (
        "# Core Concepts\n\n"
        "Top intro paragraph.\n\n"
        "## Scores [#scores]\n\n"
        "Scores store evaluation results.\n\n"
        "### Score Types {#score-types}\n\n"
        "Numeric, categorical, boolean, text.\n\n"
        "## Experiments [#experiments]\n\n"
        "Experiments evaluate datasets.\n"
    )
    doc = _make_doc(content)
    chunks = chunk_document(doc, ChunkingConfig(size_tokens=200, overlap_tokens=20))

    assert [c.heading_path for c in chunks] == [
        "Core Concepts",
        "Core Concepts > Scores",
        "Core Concepts > Scores > Score Types",
        "Core Concepts > Experiments",
    ]
    for chunk in chunks:
        assert doc.content[chunk.start_char : chunk.end_char] == chunk.text
    assert "## Scores [#scores]" in chunks[1].text


def test_hashes_inside_fenced_code_blocks_do_not_split_headings() -> None:
    content = (
        "## Faithfulness\n\n"
        "Example code:\n\n"
        "```python\n"
        "# Setup LLM\n"
        "## Not a heading\n"
        "client = AsyncOpenAI()\n"
        "```\n\n"
        "~~~bash\n"
        "# Shell comment\n"
        "echo hi\n"
        "~~~\n"
    )
    doc = _make_doc(content, doc="ragas/faithfulness.md", source="ragas")
    chunks = chunk_document(doc, ChunkingConfig(size_tokens=200, overlap_tokens=20))

    assert len(chunks) == 1
    assert chunks[0].heading_path == "Faithfulness"
    assert "# Setup LLM" in chunks[0].text
    assert "# Shell comment" in chunks[0].text


def test_frontmatter_stripped_while_preserving_exact_source_offsets() -> None:
    content = (
        "---\n"
        "title: Prompt Caching\n"
        "description: How caching works\n"
        "---\n\n"
        "Intro before any heading.\n\n"
        "## TTL\n\n"
        "Default cache TTL is 60 seconds.\n"
    )
    doc = _make_doc(content, title="Prompt Caching")
    chunks = chunk_document(doc, ChunkingConfig(size_tokens=200, overlap_tokens=20))

    assert len(chunks) == 2
    assert chunks[0].heading_path == "Prompt Caching"
    assert "---" not in chunks[0].text
    assert chunks[0].text == "Intro before any heading."
    assert chunks[1].heading_path == "TTL"
    for chunk in chunks:
        assert doc.content[chunk.start_char : chunk.end_char] == chunk.text


def test_empty_parent_heading_is_carried_into_subheading() -> None:
    content = "# Evaluation\n\n## evaluate()\n\n::: ragas.evaluation.evaluate\n"
    doc = _make_doc(content, doc="ragas/references/evaluate.md", source="ragas")
    chunks = chunk_document(doc, ChunkingConfig(size_tokens=200, overlap_tokens=20))

    assert len(chunks) == 1
    assert chunks[0].heading_path == "Evaluation > evaluate()"
    assert "::: ragas.evaluation.evaluate" in chunks[0].text
    assert doc.content[chunks[0].start_char : chunks[0].end_char] == chunks[0].text


def test_oversized_section_enforces_size_budget_and_exact_overlap() -> None:
    words = [f"word{i}" for i in range(180)]
    body = " ".join(words)
    content = f"# Long Section\n\n{body}\n"
    doc = _make_doc(content)
    config = ChunkingConfig(size_tokens=60, overlap_tokens=15)

    chunks = chunk_document(doc, config)

    assert len(chunks) >= 4
    for chunk in chunks:
        assert 1 <= chunk.token_count <= config.size_tokens
        assert count_tokens(chunk.text) == chunk.token_count
        assert chunk.heading_path == "Long Section"
        assert doc.content[chunk.start_char : chunk.end_char] == chunk.text

    for prev_chunk, next_chunk in zip(chunks, chunks[1:], strict=False):
        prev_tokens = [
            prev_chunk.text[s:e] for s, e in tokenize_with_spans(prev_chunk.text)
        ]
        next_tokens = [
            next_chunk.text[s:e] for s, e in tokenize_with_spans(next_chunk.text)
        ]
        assert prev_tokens[-config.overlap_tokens :] == next_tokens[: config.overlap_tokens]


def test_zero_overlap_and_tiny_document() -> None:
    tiny = _make_doc("::: ragas.run_config\n", doc="ragas/references/run_config.md", source="ragas")
    chunks = chunk_document(tiny, ChunkingConfig(size_tokens=128, overlap_tokens=0))
    assert len(chunks) == 1
    assert chunks[0].text == "::: ragas.run_config"
    assert chunks[0].token_count == count_tokens(chunks[0].text)

    long_doc = _make_doc("# Big\n\n" + " ".join(f"tok{i}" for i in range(100)))
    no_overlap_chunks = chunk_document(long_doc, ChunkingConfig(size_tokens=30, overlap_tokens=0))
    assert len(no_overlap_chunks) >= 4
    for prev_chunk, next_chunk in zip(no_overlap_chunks, no_overlap_chunks[1:], strict=False):
        assert prev_chunk.end_char <= next_chunk.start_char


def test_chunk_ids_are_stable_and_unique() -> None:
    body = "# Title\n\n" + " ".join(f"alpha{i}" for i in range(90))
    doc_a = _make_doc(body, doc="langfuse/a.mdx")
    doc_b = _make_doc(body, doc="langfuse/b.mdx")
    config = ChunkingConfig(size_tokens=40, overlap_tokens=10)

    run1 = chunk_documents([doc_a, doc_b], config)
    run2 = chunk_documents([doc_b, doc_a], config)

    ids_by_doc_1 = {c.doc: [x.chunk_id for x in run1 if x.doc == c.doc] for c in run1}
    ids_by_doc_2 = {c.doc: [x.chunk_id for x in run2 if x.doc == c.doc] for c in run2}
    assert ids_by_doc_1 == ids_by_doc_2

    all_ids = [c.chunk_id for c in run1]
    assert len(all_ids) == len(set(all_ids))
    assert set(ids_by_doc_1["langfuse/a.mdx"]).isdisjoint(set(ids_by_doc_1["langfuse/b.mdx"]))


def test_index_text_enriches_with_heading_path() -> None:
    doc = _make_doc("# Top\n\n## Child\n\nBody text here.\n")
    chunks = chunk_document(doc, ChunkingConfig(size_tokens=100, overlap_tokens=10))
    assert chunks[0].index_text().startswith("Top > Child\n\n")


def test_pinned_corpus_chunking_invariants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Smoke-check chunker invariants across the real 132-doc pinned corpus offline."""
    for name in list(os.environ):
        if name.lower().split("__", maxsplit=1)[0] in Settings.model_fields:
            monkeypatch.delenv(name)
    (tmp_path / "config").mkdir()
    copyfile(ROOT / "config/app.yaml", tmp_path / "config/app.yaml")
    monkeypatch.chdir(tmp_path)
    settings = Settings()

    monkeypatch.chdir(ROOT)
    docs = load_corpus(settings.ingest)
    assert len(docs) == 132

    chunks = chunk_documents(docs, settings.chunking)
    assert len(chunks) > len(docs)

    docs_by_path = {d.doc: d for d in docs}
    seen_ids: set[str] = set()
    for chunk in chunks:
        assert 1 <= chunk.token_count <= settings.chunking.size_tokens
        assert chunk.chunk_id not in seen_ids
        seen_ids.add(chunk.chunk_id)
        assert docs_by_path[chunk.doc].content[chunk.start_char : chunk.end_char] == chunk.text
