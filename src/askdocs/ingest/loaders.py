"""Pinned documentation sync and deterministic corpus loaders (M1)."""

from __future__ import annotations

import io
import re
import tarfile
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath

import yaml
from pydantic import BaseModel, ConfigDict

from askdocs.config import CorpusSourceConfig, IngestConfig

ArchiveFetcher = Callable[[str, str], bytes]

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)
_H1_RE = re.compile(r"^#\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")
_TRAILING_ANCHOR_RE = re.compile(r"\s*(?:\[#[^\]]+\]|\{#[^}]+\})\s*$")

_DEFAULT_SELECTION_POLICY = """## Selection Policy

Included:
- Core concepts
- RAG and evaluation metrics
- Evaluation workflows
- Langfuse observability and tracing
- Langfuse experiments and scores
- Prompt management
- Ragas datasets and test generation
- Relevant SDK/reference material

Excluded:
- Navigation-only pages
- Version migration guides
- Vendor-specific tutorials not central to the project
- UI-only documentation with little standalone technical content
- Redirects and thin placeholder pages
"""


class Document(BaseModel):
    """A single documentation file loaded from the local corpus."""

    model_config = ConfigDict(frozen=True)

    doc: str
    source: str
    title: str
    content: str


class SyncReport(BaseModel):
    """Summary returned after syncing pinned documentation sources."""

    model_config = ConfigDict(frozen=True)

    sources_file: Path
    counts_by_source: dict[str, int]
    total_documents: int


def read_manifest(manifest_path: Path) -> list[str]:
    """Read, validate, deduplicate, and sort relative paths from a manifest file."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    entries: set[str] = set()
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        posix = PurePosixPath(line)
        if posix.is_absolute() or ".." in posix.parts or "\\" in line:
            raise ValueError(f"Manifest contains unsafe path {line!r} in {manifest_path}")
        entries.add(posix.as_posix())
    return sorted(entries)


def download_github_archive(repo_url: str, commit: str, timeout_s: float = 60.0) -> bytes:
    """Download a pinned commit tarball from a GitHub repository."""
    normalized = repo_url.rstrip("/")
    if not normalized.startswith("https://"):
        raise ValueError(f"Repository URL must use https://, got {repo_url!r}")
    if normalized.endswith(".git"):
        normalized = normalized[:-4]
    archive_url = f"{normalized}/archive/{commit}.tar.gz"
    request = urllib.request.Request(
        archive_url,
        headers={"User-Agent": "askdocs-ingest/0.1"},
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        data: bytes = response.read()
    return data


def _extract_manifest_files(
    archive_bytes: bytes,
    source: CorpusSourceConfig,
    manifest_paths: Sequence[str],
) -> int:
    """Extract manifest-listed files from a commit tarball and prune stale files."""
    upstream_prefix = PurePosixPath(source.upstream_root.strip("/")).as_posix()
    local_root = Path(source.local_root)
    wanted = set(manifest_paths)

    extracted: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            parts = PurePosixPath(member.name).parts
            if len(parts) < 2:
                continue
            rel_in_repo = PurePosixPath(*parts[1:]).as_posix()
            prefix_with_slash = f"{upstream_prefix}/"
            if not rel_in_repo.startswith(prefix_with_slash):
                continue
            rel_doc = rel_in_repo[len(prefix_with_slash) :]
            if rel_doc in wanted:
                file_obj = tar.extractfile(member)
                if file_obj is not None:
                    extracted[rel_doc] = file_obj.read()

    missing = sorted(wanted - set(extracted))
    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"Missing {len(missing)} manifest file(s) in {source.repo}@{source.commit}: {preview}"
        )

    local_root.mkdir(parents=True, exist_ok=True)
    for rel_doc, payload in extracted.items():
        target = local_root / rel_doc
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)

    _prune_stale_files(local_root, wanted)
    return len(extracted)


def _prune_stale_files(local_root: Path, expected_rel_paths: set[str]) -> None:
    """Delete files under local_root that are not in expected_rel_paths."""
    for existing in sorted(local_root.rglob("*"), reverse=True):
        if existing.is_file():
            rel = existing.relative_to(local_root).as_posix()
            if rel not in expected_rel_paths:
                existing.unlink()
        elif existing.is_dir():
            try:
                existing.rmdir()
            except OSError:
                pass


def render_sources_markdown(
    sources: Sequence[CorpusSourceConfig],
    counts_by_source: Mapping[str, int],
    existing_sources_md: str | None = None,
) -> str:
    """Render deterministic data/corpus/SOURCES.md content for pinned sources."""
    lines: list[str] = ["# Corpus Sources", ""]
    total = 0
    for source in sources:
        count = counts_by_source.get(source.name, 0)
        total += count
        upstream_root = source.upstream_root.strip("/") + "/"
        local_root = source.local_root.rstrip("/") + "/"
        lines.extend(
            [
                f"## {source.name.capitalize()}",
                "",
                f"- Repository: {source.repo}",
                f"- Commit: {source.commit}",
                f"- Upstream root: `{upstream_root}`",
                f"- Selection manifest: `{source.manifest}`",
                f"- Local root: `{local_root}`",
                f"- Selected documents: {count}",
                "",
            ]
        )

    lines.extend(
        [
            "## Snapshot",
            "",
            f"- Total documents: {total}",
            "- Formats: Markdown and MDX",
            "",
        ]
    )

    policy_block = _DEFAULT_SELECTION_POLICY
    if existing_sources_md is not None:
        marker = "## Selection Policy"
        idx = existing_sources_md.find(marker)
        if idx != -1:
            policy_block = existing_sources_md[idx:].rstrip() + "\n"

    return "\n".join(lines) + "\n" + policy_block


def sync_corpus(
    ingest_config: IngestConfig,
    fetcher: ArchiveFetcher | None = None,
) -> SyncReport:
    """Download pinned docs for all configured sources and write SOURCES.md."""
    fetch = fetcher or download_github_archive
    counts_by_source: dict[str, int] = {}

    for source in ingest_config.sources:
        manifest_paths = read_manifest(Path(source.manifest))
        archive_bytes = fetch(source.repo, source.commit)
        counts_by_source[source.name] = _extract_manifest_files(
            archive_bytes, source, manifest_paths
        )

    sources_file = Path(ingest_config.corpus_dir) / "SOURCES.md"
    existing = sources_file.read_text(encoding="utf-8") if sources_file.exists() else None
    rendered = render_sources_markdown(ingest_config.sources, counts_by_source, existing)
    sources_file.parent.mkdir(parents=True, exist_ok=True)
    sources_file.write_text(rendered, encoding="utf-8")

    return SyncReport(
        sources_file=sources_file,
        counts_by_source=counts_by_source,
        total_documents=sum(counts_by_source.values()),
    )


def extract_document_title(content: str, fallback: str) -> str:
    """Extract a document title from YAML frontmatter, first H1 heading, or fallback."""
    body = content
    fm_match = _FRONTMATTER_RE.match(content)
    if fm_match is not None:
        try:
            parsed = yaml.safe_load(fm_match.group(1))
        except yaml.YAMLError:
            parsed = None
        if isinstance(parsed, dict):
            raw_title = parsed.get("title")
            if isinstance(raw_title, str):
                title = raw_title.strip()
                if title:
                    return title
        body = content[fm_match.end() :]

    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in body.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match is not None:
            marker = fence_match.group(1)
            info = fence_match.group(2)
            if not in_fence:
                if marker[0] == "`" and "`" in info:
                    pass
                else:
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                    continue
            elif marker[0] == fence_char and len(marker) >= fence_len and not info.strip():
                in_fence = False
                continue
        if in_fence:
            continue
        h1_match = _H1_RE.match(line)
        if h1_match is not None:
            cleaned = _TRAILING_ANCHOR_RE.sub("", h1_match.group(1)).strip()
            if cleaned:
                return cleaned
    return fallback


def load_documents_from_dir(
    root: Path,
    source: str,
    corpus_root: Path,
    manifest_paths: Sequence[str] | None = None,
) -> list[Document]:
    """Load UTF-8 Markdown/MDX documents from a source directory in deterministic order."""
    if manifest_paths is not None:
        paths = [root / rel for rel in sorted(manifest_paths)]
    else:
        paths = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".mdx"}
        )

    missing = [p for p in paths if not p.exists()]
    if missing:
        preview = ", ".join(str(p) for p in missing[:3])
        raise FileNotFoundError(
            f"Corpus files missing for source '{source}' ({len(missing)} missing, e.g. {preview}). "
            "Run `uv run python -m askdocs.ingest --sync` to download the pinned corpus."
        )

    documents: list[Document] = []
    for path in paths:
        content = path.read_text(encoding="utf-8")
        rel_doc = path.relative_to(corpus_root).as_posix()
        title = extract_document_title(content, fallback=path.stem)
        documents.append(Document(doc=rel_doc, source=source, title=title, content=content))
    return documents


def load_corpus(ingest_config: IngestConfig) -> list[Document]:
    """Load all pinned corpus documents configured in IngestConfig."""
    corpus_root = Path(ingest_config.corpus_dir)
    documents: list[Document] = []
    for source in ingest_config.sources:
        manifest_paths = read_manifest(Path(source.manifest))
        documents.extend(
            load_documents_from_dir(
                root=Path(source.local_root),
                source=source.name,
                corpus_root=corpus_root,
                manifest_paths=manifest_paths,
            )
        )
    return sorted(documents, key=lambda doc: doc.doc)
