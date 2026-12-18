"""Pydantic v2 request and response schemas for the Ask My Docs API (M4)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AskRequest(BaseModel):
    """Request payload for POST /ask."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, gt=0, le=20)

    @field_validator("question")
    @classmethod
    def validate_non_blank_question(cls, value: str) -> str:
        """Reject whitespace-only questions."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class CitationResponse(BaseModel):
    """A verified supporting citation in an /ask response."""

    model_config = ConfigDict(frozen=True)

    doc: str
    chunk_id: str
    quote: str


class UsageResponse(BaseModel):
    """Token counts and USD cost for an /ask request."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class AskResponse(BaseModel):
    """Response payload for POST /ask matching docs/SPEC.md."""

    model_config = ConfigDict(frozen=True)

    answer: str
    citations: list[CitationResponse]
    refused: bool
    trace_id: str
    latency_ms: int
    usage: UsageResponse


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "degraded"]
    qdrant_ok: bool
    bm25_loaded: bool
    reranker_loaded: bool
    llm_configured: bool
