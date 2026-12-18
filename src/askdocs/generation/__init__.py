"""Grounded answer generation and citation enforcement (M4)."""

from askdocs.generation.citations import (
    Citation,
    GenerationResult,
    GroundedGenerator,
    RawCitation,
    RawGenerationPayload,
    RefusalReason,
    ValidationResult,
    parse_llm_json,
    passes_confidence_gate,
    quote_matches_chunk,
    validate_generation,
)
from askdocs.generation.llm import LLMClient, LLMMessage, LLMResponse, OpenAILLMClient, TokenUsage
from askdocs.generation.prompts import (
    REFUSAL_MESSAGE,
    build_corrective_messages,
    build_generation_messages,
    format_context_chunks,
)

__all__ = [
    "REFUSAL_MESSAGE",
    "Citation",
    "GenerationResult",
    "GroundedGenerator",
    "LLMClient",
    "LLMMessage",
    "LLMResponse",
    "OpenAILLMClient",
    "RawCitation",
    "RawGenerationPayload",
    "RefusalReason",
    "TokenUsage",
    "ValidationResult",
    "build_corrective_messages",
    "build_generation_messages",
    "format_context_chunks",
    "parse_llm_json",
    "passes_confidence_gate",
    "quote_matches_chunk",
    "validate_generation",
]
