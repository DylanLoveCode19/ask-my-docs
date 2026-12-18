"""Heading-aware Markdown/MDX chunking with stable identifiers (M1)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass

import yaml
from pydantic import BaseModel, ConfigDict

from askdocs.config import ChunkingConfig
from askdocs.ingest.loaders import Document

_TOKEN_RE = re.compile(r"[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]")
_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
_TRAILING_ANCHOR_RE = re.compile(r"\s*(?:\[#[^\]]+\]|\{#[^}]+\})\s*$")


class Chunk(BaseModel):
    """A single heading-scoped, token-bounded chunk of a documentation file."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc: str
    source: str
    heading_path: str
    text: str
    start_char: int
    end_char: int
    token_count: int

    def index_text(self) -> str:
        """Return text enriched with heading_path for dense and BM25 indexing."""
        if not self.heading_path:
            return self.text
        return f"{self.heading_path}\n\n{self.text}"


@dataclass(frozen=True)
class MarkdownSection:
    """A contiguous heading-scoped character slice in a Markdown document."""

    heading_path: str
    start_char: int
    end_char: int


def tokenize_with_spans(text: str) -> list[tuple[int, int]]:
    """Tokenize text offline and return exact (start, end) character spans."""
    return [(match.start(), match.end()) for match in _TOKEN_RE.finditer(text)]


def count_tokens(text: str) -> int:
    """Count deterministic offline tokens in text."""
    return len(tokenize_with_spans(text))


def make_chunk_id(doc: str, start_char: int) -> str:
    """Return a stable 16-character hex identifier derived from doc and offset."""
    digest = hashlib.sha256(f"{doc}:{start_char}".encode()).hexdigest()
    return digest[:16]


def strip_frontmatter(content: str) -> tuple[dict[str, str], int]:
    """Parse optional leading YAML frontmatter and return (string_metadata, body_start)."""
    match = _FRONTMATTER_RE.match(content)
    if match is None:
        return {}, 0
    try:
        parsed = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return {}, match.end()
    metadata: dict[str, str] = {}
    if isinstance(parsed, dict):
        for key, value in parsed.items():
            if isinstance(key, str) and isinstance(value, str):
                metadata[key] = value.strip()
    return metadata, match.end()


def _clean_heading(raw_heading: str) -> str:
    """Remove trailing custom anchors and closing ATX hashes from heading text."""
    cleaned = _TRAILING_ANCHOR_RE.sub("", raw_heading).strip()
    cleaned = re.sub(r"\s+#+\s*$", "", cleaned).strip()
    return cleaned


def split_markdown_sections(content: str, fallback_title: str = "") -> list[MarkdownSection]:
    """Split Markdown/MDX content into heading-scoped sections preserving code fences."""
    frontmatter, body_start = strip_frontmatter(content)
    root_title = frontmatter.get("title") or fallback_title

    sections: list[MarkdownSection] = []
    heading_stack: list[tuple[int, str]] = []
    section_start: int | None = None
    section_heading_path = root_title
    section_has_body = False
    section_heading_level: int | None = None

    in_fence = False
    fence_char = ""
    fence_len = 0
    offset = body_start

    for line in content[body_start:].splitlines(keepends=True):
        line_start = offset
        offset += len(line)
        stripped = line.strip()

        fence_match = _FENCE_RE.match(line)
        if fence_match is not None:
            marker = fence_match.group(1)
            info = fence_match.group(2)
            if not in_fence:
                if not (marker[0] == "`" and "`" in info):
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and not info.strip():
                in_fence = False

            if section_start is None:
                section_start = line_start
                section_heading_path = root_title
            section_has_body = True
            continue

        if not in_fence:
            heading_match = _HEADING_RE.match(line.rstrip("\r\n"))
            if heading_match is not None:
                level = len(heading_match.group(1))
                title = _clean_heading(heading_match.group(2))

                if section_start is not None and section_has_body:
                    sections.append(
                        MarkdownSection(
                            heading_path=section_heading_path,
                            start_char=section_start,
                            end_char=line_start,
                        )
                    )
                elif (
                    section_start is not None
                    and section_heading_level is not None
                    and level <= section_heading_level
                    and not section_has_body
                ):
                    # Discard empty sibling/parent heading that had no body content.
                    pass

                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))

                section_start = line_start
                section_heading_path = " > ".join(item_title for _, item_title in heading_stack)
                section_heading_level = level
                section_has_body = False
                continue

        if stripped:
            if section_start is None:
                section_start = line_start
                section_heading_path = root_title
            section_has_body = True

    if section_start is not None and section_has_body:
        sections.append(
            MarkdownSection(
                heading_path=section_heading_path,
                start_char=section_start,
                end_char=len(content),
            )
        )

    if not sections and content[body_start:].strip():
        sections.append(
            MarkdownSection(
                heading_path=section_heading_path or root_title,
                start_char=body_start,
                end_char=len(content),
            )
        )

    return sections


def _choose_window_end(
    text: str,
    spans: Sequence[tuple[int, int]],
    start_idx: int,
    max_end_idx: int,
    overlap_tokens: int,
) -> int:
    """Prefer ending a chunk on a nearby paragraph or line break while ensuring progress."""
    total = len(spans)
    if max_end_idx >= total:
        return total

    window_size = max_end_idx - start_idx
    snap_margin = max(1, window_size // 5)
    min_end_idx = max(start_idx + overlap_tokens + 1, max_end_idx - snap_margin)

    for delimiter in ("\n\n", "\n"):
        for candidate_end in range(max_end_idx, min_end_idx - 1, -1):
            gap = text[spans[candidate_end - 1][1] : spans[candidate_end][0]]
            if delimiter in gap:
                return candidate_end
    return max_end_idx


def _chunk_section(
    document: Document,
    section: MarkdownSection,
    config: ChunkingConfig,
) -> list[Chunk]:
    """Split a single MarkdownSection into token-bounded overlapping chunks."""
    raw_slice = document.content[section.start_char : section.end_char]
    lstrip_slice = raw_slice.lstrip()
    if not lstrip_slice:
        return []
    leading_ws = len(raw_slice) - len(lstrip_slice)
    trimmed = lstrip_slice.rstrip()
    base_start = section.start_char + leading_ws

    spans = tokenize_with_spans(trimmed)
    if not spans:
        return []

    total_tokens = len(spans)
    if total_tokens <= config.size_tokens:
        abs_end = base_start + len(trimmed)
        return [
            Chunk(
                chunk_id=make_chunk_id(document.doc, base_start),
                doc=document.doc,
                source=document.source,
                heading_path=section.heading_path,
                text=trimmed,
                start_char=base_start,
                end_char=abs_end,
                token_count=total_tokens,
            )
        ]

    chunks: list[Chunk] = []
    start_idx = 0
    while start_idx < total_tokens:
        max_end_idx = min(start_idx + config.size_tokens, total_tokens)
        end_idx = _choose_window_end(
            trimmed, spans, start_idx, max_end_idx, config.overlap_tokens
        )
        rel_start = spans[start_idx][0]
        rel_end = spans[end_idx - 1][1]
        chunk_text = trimmed[rel_start:rel_end]
        abs_start = base_start + rel_start
        abs_end = base_start + rel_end
        chunks.append(
            Chunk(
                chunk_id=make_chunk_id(document.doc, abs_start),
                doc=document.doc,
                source=document.source,
                heading_path=section.heading_path,
                text=chunk_text,
                start_char=abs_start,
                end_char=abs_end,
                token_count=end_idx - start_idx,
            )
        )
        if end_idx >= total_tokens:
            break
        start_idx = max(start_idx + 1, end_idx - config.overlap_tokens)

    return chunks


def chunk_document(document: Document, config: ChunkingConfig) -> list[Chunk]:
    """Chunk a single Document by headings first, then by token budget with overlap."""
    sections = split_markdown_sections(document.content, fallback_title=document.title)
    chunks: list[Chunk] = []
    for section in sections:
        chunks.extend(_chunk_section(document, section, config))
    return chunks


def chunk_documents(documents: Sequence[Document], config: ChunkingConfig) -> list[Chunk]:
    """Chunk a sequence of Documents into a flat list of Chunks."""
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, config))
    return chunks
