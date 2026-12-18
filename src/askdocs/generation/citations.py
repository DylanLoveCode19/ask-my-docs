"""Citation validation, confidence gating, corrective retry, and refusal handling (M4)."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from askdocs.config import GenerationConfig
from askdocs.generation.llm import LLMClient, TokenUsage
from askdocs.generation.prompts import (
    REFUSAL_MESSAGE,
    build_corrective_messages,
    build_generation_messages,
)
from askdocs.obs.cost import compute_cost_usd
from askdocs.obs.tracing import NoopTracer, Tracer
from askdocs.retrieval.fusion import RetrievedChunk

RefusalReason = Literal["low_confidence", "llm_refused", "citation_validation_failed"]

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")


class Citation(BaseModel):
    """A verified citation mapping a supporting quote to a retrieved chunk and doc."""

    model_config = ConfigDict(frozen=True)

    doc: str
    chunk_id: str
    quote: str


class RawCitation(BaseModel):
    """Unverified citation emitted by the LLM JSON payload."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class RawGenerationPayload(BaseModel):
    """Structured JSON schema expected from the LLM."""

    model_config = ConfigDict(extra="ignore")

    answer: str = ""
    refused: bool = False
    citations: list[RawCitation] = Field(default_factory=list)


class ValidationResult(BaseModel):
    """Result of validating a parsed LLM payload against retrieved chunks."""

    model_config = ConfigDict(frozen=True)

    valid: bool
    refused: bool
    answer: str
    citations: list[Citation]
    errors: list[str]


class GenerationResult(BaseModel):
    """Final grounded generation output including usage, latency, and refusal reason."""

    model_config = ConfigDict(frozen=True)

    answer: str
    citations: list[Citation]
    refused: bool
    refusal_reason: RefusalReason | None = None
    attempts: int
    usage: TokenUsage
    generate_ms: float
    validate_ms: float


def _normalize_ws(text: str) -> str:
    return " ".join(text.lower().split())


def _strip_markdown(text: str) -> str:
    without_links = _MD_LINK_RE.sub(r"\1", text)
    return without_links.replace("`", "").replace("*", "")


def quote_matches_chunk(
    quote: str,
    chunk_text: str,
    *,
    min_quote_chars: int = 12,
    match_threshold: float = 0.90,
) -> bool:
    """Return True if quote is a verbatim or near-verbatim substring of chunk_text."""
    norm_quote = _normalize_ws(quote)
    if len(norm_quote) < min_quote_chars:
        return False

    norm_chunk = _normalize_ws(chunk_text)
    if norm_quote in norm_chunk:
        return True

    md_quote = _normalize_ws(_strip_markdown(quote))
    if len(md_quote) < min_quote_chars:
        return False
    md_chunk = _normalize_ws(_strip_markdown(chunk_text))
    if md_quote in md_chunk:
        return True

    if match_threshold >= 1.0 or len(md_chunk) < int(len(md_quote) * match_threshold):
        return False

    matcher = SequenceMatcher(None, md_quote, md_chunk, autojunk=False)
    blocks = [blk for blk in matcher.get_matching_blocks() if blk.size > 0]
    if not blocks:
        return False

    q_len = len(md_quote)
    candidate_starts: set[int] = set()
    for blk in sorted(blocks, key=lambda b: b.size, reverse=True)[:5]:
        start = max(0, blk.b - blk.a)
        candidate_starts.add(start)

    for start in candidate_starts:
        for delta in (0, -2, 2):
            end = min(len(md_chunk), start + q_len + delta)
            if end <= start:
                continue
            window = md_chunk[start:end]
            ratio = SequenceMatcher(None, md_quote, window, autojunk=False).ratio()
            if ratio >= match_threshold:
                return True
    return False


def parse_llm_json(raw_text: str) -> tuple[RawGenerationPayload | None, list[str]]:
    """Parse raw LLM text (stripping optional markdown fences) into RawGenerationPayload."""
    cleaned = raw_text.strip()
    fence_match = _FENCE_RE.match(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, [f"Malformed JSON output: {exc.msg}"]

    if not isinstance(parsed, dict):
        return None, ["JSON output must be an object with keys answer, refused, citations"]

    try:
        payload = RawGenerationPayload.model_validate(parsed)
    except ValidationError as exc:
        return None, [f"JSON schema validation failed: {exc.errors()[0]['msg']}"]
    return payload, []


def validate_generation(
    payload: RawGenerationPayload,
    retrieved_chunks: Sequence[RetrievedChunk],
    config: GenerationConfig,
) -> ValidationResult:
    """Validate citations against retrieved chunks and enforce grounded-answer invariants."""
    if payload.refused:
        return ValidationResult(
            valid=True,
            refused=True,
            answer=REFUSAL_MESSAGE,
            citations=[],
            errors=[],
        )

    errors: list[str] = []
    answer = payload.answer.strip()
    if not answer:
        errors.append("Answer must not be empty when refused is false")
    if not payload.citations:
        errors.append("Non-refused answer must include at least one citation")

    chunk_by_id = {rc.chunk.chunk_id: rc.chunk for rc in retrieved_chunks}
    verified: list[Citation] = []
    seen_pairs: set[tuple[str, str]] = set()

    for item in payload.citations:
        cid = item.chunk_id.strip()
        quote = item.quote.strip()
        chunk = chunk_by_id.get(cid)
        if chunk is None:
            errors.append(f"Unknown chunk_id '{cid}' (not in retrieved context)")
            continue
        if not quote_matches_chunk(
            quote,
            chunk.text,
            min_quote_chars=config.min_quote_chars,
            match_threshold=config.quote_match_threshold,
        ):
            errors.append(
                f"Quote for chunk '{cid}' is not a verbatim substring of the retrieved chunk"
            )
            continue
        key = (cid, quote)
        if key not in seen_pairs:
            seen_pairs.add(key)
            verified.append(Citation(doc=chunk.doc, chunk_id=cid, quote=quote))

    if not errors and not verified:
        errors.append("Non-refused answer must include at least one valid citation")

    return ValidationResult(
        valid=len(errors) == 0,
        refused=False,
        answer=answer,
        citations=verified if not errors else [],
        errors=errors,
    )


def passes_confidence_gate(
    retrieved_chunks: Sequence[RetrievedChunk],
    config: GenerationConfig,
) -> bool:
    """Return True if retrieved context exists and top-1 score meets min_rerank_score."""
    if not retrieved_chunks:
        return False
    return retrieved_chunks[0].score >= config.min_rerank_score


class GroundedGenerator:
    """Executes confidence gating, JSON LLM generation, citation validation, and retry/refusal."""

    def __init__(
        self,
        llm_client: LLMClient,
        config: GenerationConfig,
        *,
        price_input_per_m: float = 0.0,
        price_output_per_m: float = 0.0,
        tracer: Tracer | None = None,
    ) -> None:
        self._llm = llm_client
        self._config = config
        self._price_input_per_m = price_input_per_m
        self._price_output_per_m = price_output_per_m
        self._tracer: Tracer = tracer or NoopTracer()

    def generate(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> GenerationResult:
        """Generate a grounded, citation-verified answer or return a safe refusal."""
        if not passes_confidence_gate(retrieved_chunks, self._config):
            return GenerationResult(
                answer=REFUSAL_MESSAGE,
                citations=[],
                refused=True,
                refusal_reason="low_confidence",
                attempts=0,
                usage=TokenUsage(),
                generate_ms=0.0,
                validate_ms=0.0,
            )

        messages = build_generation_messages(question, retrieved_chunks)
        allowed_ids = [rc.chunk.chunk_id for rc in retrieved_chunks]
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_generate_ms = 0.0
        total_validate_ms = 0.0
        max_attempts = 1 + self._config.max_retries

        for attempt in range(1, max_attempts + 1):
            with self._tracer.start_generation(
                "generate",
                input=[{"role": m.role, "content": m.content} for m in messages],
                metadata={
                    "attempt": attempt,
                    "temperature": self._config.temperature,
                    "max_tokens": self._config.max_tokens,
                    "context_chunk_count": len(retrieved_chunks),
                },
            ) as gen_span:
                gen_start = time.perf_counter()
                response = self._llm.complete(
                    messages,
                    temperature=self._config.temperature,
                    max_tokens=self._config.max_tokens,
                    json_mode=True,
                )
                attempt_generate_ms = (time.perf_counter() - gen_start) * 1000.0
                attempt_in_cost = compute_cost_usd(
                    response.prompt_tokens,
                    0,
                    price_input_per_m=self._price_input_per_m,
                    price_output_per_m=0.0,
                )
                attempt_out_cost = compute_cost_usd(
                    0,
                    response.completion_tokens,
                    price_input_per_m=0.0,
                    price_output_per_m=self._price_output_per_m,
                )
                gen_span.update(
                    model=response.model or None,
                    output=response.content,
                    usage_details={
                        "input": response.prompt_tokens,
                        "output": response.completion_tokens,
                        "total": response.prompt_tokens + response.completion_tokens,
                    },
                    cost_details={
                        "input": attempt_in_cost,
                        "output": attempt_out_cost,
                        "total": attempt_in_cost + attempt_out_cost,
                    },
                    metadata={"attempt": attempt, "latency_ms": round(attempt_generate_ms, 3)},
                )
            total_generate_ms += attempt_generate_ms
            total_prompt_tokens += response.prompt_tokens
            total_completion_tokens += response.completion_tokens

            with self._tracer.start_span(
                "validate_citations",
                input={
                    "attempt": attempt,
                    "allowed_chunk_ids": allowed_ids,
                },
            ) as val_span:
                val_start = time.perf_counter()
                payload, errors = parse_llm_json(response.content)
                validation: ValidationResult | None = None
                if payload is not None:
                    validation = validate_generation(payload, retrieved_chunks, self._config)
                    errors = validation.errors
                attempt_validate_ms = (time.perf_counter() - val_start) * 1000.0
                val_span.update(
                    output={
                        "valid": validation.valid if validation is not None else False,
                        "refused": validation.refused if validation is not None else False,
                        "citation_count": (
                            len(validation.citations) if validation is not None else 0
                        ),
                        "errors": errors,
                    },
                    metadata={"attempt": attempt, "latency_ms": round(attempt_validate_ms, 3)},
                )
            total_validate_ms += attempt_validate_ms

            usage = TokenUsage(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                cost_usd=compute_cost_usd(
                    total_prompt_tokens,
                    total_completion_tokens,
                    price_input_per_m=self._price_input_per_m,
                    price_output_per_m=self._price_output_per_m,
                ),
            )

            if validation is not None and validation.valid:
                return GenerationResult(
                    answer=validation.answer,
                    citations=validation.citations,
                    refused=validation.refused,
                    refusal_reason="llm_refused" if validation.refused else None,
                    attempts=attempt,
                    usage=usage,
                    generate_ms=total_generate_ms,
                    validate_ms=total_validate_ms,
                )

            if attempt < max_attempts:
                messages = build_corrective_messages(
                    messages,
                    failed_output=response.content,
                    errors=errors,
                    allowed_chunk_ids=allowed_ids,
                )

        final_usage = TokenUsage(
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            cost_usd=compute_cost_usd(
                total_prompt_tokens,
                total_completion_tokens,
                price_input_per_m=self._price_input_per_m,
                price_output_per_m=self._price_output_per_m,
            ),
        )
        return GenerationResult(
            answer=REFUSAL_MESSAGE,
            citations=[],
            refused=True,
            refusal_reason="citation_validation_failed",
            attempts=max_attempts,
            usage=final_usage,
            generate_ms=total_generate_ms,
            validate_ms=total_validate_ms,
        )
