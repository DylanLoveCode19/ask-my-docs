"""Structured per-request latency and cost logging (M5)."""

from __future__ import annotations

import logging

from pydantic import BaseModel, ConfigDict

_REQUEST_LOGGER = logging.getLogger("askdocs.requests")


class RequestLogRecord(BaseModel):
    """Structured telemetry logged for every POST /ask request."""

    model_config = ConfigDict(frozen=True)

    event: str = "ask_request"
    trace_id: str
    question_chars: int
    top_k: int | None = None
    refused: bool
    refusal_reason: str | None = None
    citation_count: int
    attempts: int
    latency_ms: int
    bm25_ms: float
    dense_ms: float
    fuse_ms: float
    rerank_ms: float
    generate_ms: float
    validate_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


def log_ask_request(
    record: RequestLogRecord,
    *,
    logger: logging.Logger | None = None,
) -> None:
    """Emit a single structured JSON log line for an /ask request."""
    target = logger or _REQUEST_LOGGER
    target.info(record.model_dump_json())
