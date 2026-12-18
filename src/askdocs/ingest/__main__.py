"""CLI entrypoint for `python -m askdocs.ingest` / `make ingest`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from askdocs.config import Settings
from askdocs.ingest.indexer import IndexReport, run_ingestion
from askdocs.ingest.loaders import SyncReport


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m askdocs.ingest",
        description="Sync (optional), chunk, and index the Ask My Docs corpus.",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help=(
            "Re-download pinned upstream docs and regenerate data/corpus/SOURCES.md "
            "before indexing."
        ),
    )
    parser.add_argument(
        "--sync-only",
        action="store_true",
        help=(
            "Re-download pinned upstream docs and regenerate data/corpus/SOURCES.md "
            "without indexing."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ingestion CLI and print file and chunk counts."""
    args = _parse_args(argv)
    settings = Settings()
    report = run_ingestion(settings, sync=args.sync, sync_only=args.sync_only)

    if isinstance(report, SyncReport):
        sources_summary = ", ".join(
            f"{name}={count}" for name, count in sorted(report.counts_by_source.items())
        )
        print(
            f"Synced {report.total_documents} documents "
            f"({sources_summary}) -> {report.sources_file}"
        )
        return 0

    assert isinstance(report, IndexReport)
    sources_summary = ", ".join(
        f"{name}={count}" for name, count in sorted(report.counts_by_source.items())
    )
    print(f"Files indexed : {report.file_count} ({sources_summary})")
    print(
        f"Chunks created: {report.chunk_count} "
        f"(tokens min={report.min_tokens}, median={report.median_tokens}, max={report.max_tokens})"
    )
    print(
        f"Dense index   : {report.qdrant_collection} "
        f"(dim={report.vector_dim}, qdrant={settings.qdrant_url})"
    )
    print(f"BM25 index    : {report.bm25_dir}")
    print(f"Manifest      : {report.manifest_path}")
    print(f"Elapsed       : {report.elapsed_ms / 1000:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
