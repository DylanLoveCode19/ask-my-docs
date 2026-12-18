"""Offline unit tests for grounded generation, citation enforcement, retry, and refusal."""

from __future__ import annotations

import json
from collections.abc import Sequence

import pytest

from askdocs.config import GenerationConfig
from askdocs.generation.citations import (
    GroundedGenerator,
    parse_llm_json,
    passes_confidence_gate,
    quote_matches_chunk,
)
from askdocs.generation.llm import LLMMessage, LLMResponse, OpenAILLMClient
from askdocs.generation.prompts import REFUSAL_MESSAGE
from askdocs.ingest.chunking import Chunk
from askdocs.obs.cost import compute_cost_usd
from askdocs.retrieval.fusion import RetrievedChunk


class FakeLLMClient:
    """Deterministic fake LLM returning scripted responses and recording call prompts."""

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[LLMMessage]] = []

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool = True,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if not self._responses:
            raise AssertionError("FakeLLMClient ran out of scripted responses")
        return self._responses.pop(0)


def _retrieved_chunk(
    chunk_id: str,
    *,
    doc: str = "langfuse/prompt-management/features/caching.mdx",
    text: str = (
        "The default prompt cache TTL is **60 seconds**. "
        "You can disable caching with `cache_ttl_seconds=0`."
    ),
    score: float = 5.5,
) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        doc=doc,
        source="langfuse",
        heading_path="Prompt Caching",
        text=text,
        start_char=0,
        end_char=len(text),
        token_count=18,
    )
    return RetrievedChunk(chunk=chunk, score=score, source_stage="rerank")


def _default_gen_config() -> GenerationConfig:
    return GenerationConfig(
        temperature=0.0,
        max_tokens=512,
        timeout_s=15.0,
        max_retries=1,
        min_rerank_score=2.0,
        min_quote_chars=12,
        quote_match_threshold=0.90,
    )


def test_compute_cost_usd() -> None:
    cost = compute_cost_usd(
        prompt_tokens=1_000,
        completion_tokens=500,
        price_input_per_m=0.40,
        price_output_per_m=1.60,
    )
    assert cost == pytest.approx(0.0004 + 0.0008)
    assert compute_cost_usd(0, 0, price_input_per_m=1.0, price_output_per_m=2.0) == 0.0


def test_quote_matches_chunk_handles_verbatim_markdown_and_rejects_fakes() -> None:
    chunk_text = (
        "The default prompt cache TTL is **60 seconds**.\n"
        "You can disable caching with `cache_ttl_seconds=0`."
    )

    # Exact substring (ignoring line wrap / case)
    assert quote_matches_chunk("The default prompt cache TTL is **60 seconds**.", chunk_text)
    # Markdown delimiters stripped by LLM
    assert quote_matches_chunk("default prompt cache TTL is 60 seconds.", chunk_text)
    assert quote_matches_chunk("disable caching with cache_ttl_seconds=0.", chunk_text)
    # Minor trailing punctuation difference (near-verbatim)
    assert quote_matches_chunk("The default prompt cache TTL is 60 seconds,", chunk_text)

    # Too short (< min_quote_chars=12)
    assert not quote_matches_chunk("60 seconds", chunk_text, min_quote_chars=12)
    # Fabricated / unsupported quote
    assert not quote_matches_chunk("The default prompt cache TTL is 300 minutes.", chunk_text)
    assert not quote_matches_chunk("Redis cluster replicates prompts every hour.", chunk_text)


def test_parse_llm_json_strips_optional_code_fences() -> None:
    fenced = '```json\n{"answer": "60s", "refused": false, "citations": []}\n```'
    payload, errors = parse_llm_json(fenced)
    assert errors == []
    assert payload is not None
    assert payload.answer == "60s"

    bad_payload, bad_errors = parse_llm_json("not json at all")
    assert bad_payload is None
    assert bad_errors


def test_valid_cited_answer_passes_on_first_attempt() -> None:
    chunk = _retrieved_chunk("abc123")
    fake_llm = FakeLLMClient(
        [
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "The default cache TTL is 60 seconds.",
                        "refused": False,
                        "citations": [
                            {
                                "chunk_id": "abc123",
                                "quote": "The default prompt cache TTL is 60 seconds.",
                            }
                        ],
                    }
                ),
                prompt_tokens=200,
                completion_tokens=50,
                model="fake-model",
            )
        ]
    )
    generator = GroundedGenerator(
        llm_client=fake_llm,
        config=_default_gen_config(),
        price_input_per_m=0.50,
        price_output_per_m=1.50,
    )

    result = generator.generate("What is the default cache TTL?", [chunk])

    assert not result.refused
    assert result.refusal_reason is None
    assert result.attempts == 1
    assert result.answer == "The default cache TTL is 60 seconds."
    assert len(result.citations) == 1
    assert result.citations[0].chunk_id == "abc123"
    assert result.citations[0].doc == "langfuse/prompt-management/features/caching.mdx"
    assert result.usage.prompt_tokens == 200
    assert result.usage.completion_tokens == 50
    assert result.usage.cost_usd == pytest.approx(200 * 0.50 / 1e6 + 50 * 1.50 / 1e6)


def test_invalid_chunk_id_retries_once_and_recovers() -> None:
    chunk = _retrieved_chunk("real_chunk_1")
    fake_llm = FakeLLMClient(
        [
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "Default TTL is 60 seconds.",
                        "refused": False,
                        "citations": [
                            {
                                "chunk_id": "invented_id_999",
                                "quote": "The default prompt cache TTL is 60 seconds.",
                            }
                        ],
                    }
                ),
                prompt_tokens=150,
                completion_tokens=40,
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "answer": "Default TTL is 60 seconds.",
                        "refused": False,
                        "citations": [
                            {
                                "chunk_id": "real_chunk_1",
                                "quote": "The default prompt cache TTL is 60 seconds.",
                            }
                        ],
                    }
                ),
                prompt_tokens=220,
                completion_tokens=45,
            ),
        ]
    )
    generator = GroundedGenerator(llm_client=fake_llm, config=_default_gen_config())

    result = generator.generate("What is the default cache TTL?", [chunk])

    assert not result.refused
    assert result.attempts == 2
    assert len(fake_llm.calls) == 2
    # Corrective message should name the bad id and the allowed chunk id.
    corrective_prompt = fake_llm.calls[1][-1].content
    assert "invented_id_999" in corrective_prompt
    assert "real_chunk_1" in corrective_prompt
    assert result.citations[0].chunk_id == "real_chunk_1"
    assert result.usage.prompt_tokens == 370
    assert result.usage.completion_tokens == 85


def test_invalid_chunk_id_refuses_after_retry_exhausted() -> None:
    chunk = _retrieved_chunk("real_chunk_1")
    bad_response = LLMResponse(
        content=json.dumps(
            {
                "answer": "Default TTL is 60 seconds.",
                "refused": False,
                "citations": [
                    {
                        "chunk_id": "hallucinated_id",
                        "quote": "The default prompt cache TTL is 60 seconds.",
                    }
                ],
            }
        ),
        prompt_tokens=100,
        completion_tokens=30,
    )
    fake_llm = FakeLLMClient([bad_response, bad_response])
    generator = GroundedGenerator(llm_client=fake_llm, config=_default_gen_config())

    result = generator.generate("What is the default cache TTL?", [chunk])

    assert result.refused
    assert result.refusal_reason == "citation_validation_failed"
    assert result.answer == REFUSAL_MESSAGE
    assert result.citations == []
    assert result.attempts == 2


def test_fake_quote_triggers_retry_and_refuses_if_still_ungrounded() -> None:
    chunk = _retrieved_chunk("real_chunk_1")
    fake_quote_response = LLMResponse(
        content=json.dumps(
            {
                "answer": "The TTL is 300 minutes.",
                "refused": False,
                "citations": [
                    {
                        "chunk_id": "real_chunk_1",
                        "quote": "Prompt cache expires after 300 minutes by default.",
                    }
                ],
            }
        ),
        prompt_tokens=120,
        completion_tokens=35,
    )
    fake_llm = FakeLLMClient([fake_quote_response, fake_quote_response])
    generator = GroundedGenerator(llm_client=fake_llm, config=_default_gen_config())

    result = generator.generate("What is the default cache TTL?", [chunk])

    assert result.refused
    assert result.refusal_reason == "citation_validation_failed"
    assert result.citations == []
    assert result.attempts == 2
    assert "verbatim" in fake_llm.calls[1][-1].content.lower()


def test_no_context_and_low_confidence_refuse_without_calling_llm() -> None:
    config = _default_gen_config()
    fake_llm = FakeLLMClient([])
    generator = GroundedGenerator(llm_client=fake_llm, config=config)

    # Empty retrieved context -> refuse without LLM call
    assert not passes_confidence_gate([], config)
    empty_res = generator.generate("How do I configure SAML 2.0?", [])
    assert empty_res.refused
    assert empty_res.refusal_reason == "low_confidence"
    assert empty_res.citations == []
    assert empty_res.attempts == 0
    assert empty_res.usage.prompt_tokens == 0
    assert fake_llm.calls == []

    # Low rerank score -> refuse without LLM call
    low_score_chunk = _retrieved_chunk("c_low", score=0.5)
    assert not passes_confidence_gate([low_score_chunk], config)
    low_res = generator.generate("Does Ragas have a Golang client?", [low_score_chunk])
    assert low_res.refused
    assert low_res.refusal_reason == "low_confidence"
    assert low_res.attempts == 0
    assert fake_llm.calls == []


def test_explicit_llm_refusal_does_not_retry() -> None:
    chunk = _retrieved_chunk("c1", score=3.1)
    fake_llm = FakeLLMClient(
        [
            LLMResponse(
                content=json.dumps({"answer": "", "refused": True, "citations": []}),
                prompt_tokens=180,
                completion_tokens=15,
            )
        ]
    )
    generator = GroundedGenerator(llm_client=fake_llm, config=_default_gen_config())

    result = generator.generate("How do I configure SAML 2.0 SSO?", [chunk])

    assert result.refused
    assert result.refusal_reason == "llm_refused"
    assert result.answer == REFUSAL_MESSAGE
    assert result.citations == []
    assert result.attempts == 1
    assert len(fake_llm.calls) == 1


def test_missing_citations_on_non_refused_answer_fails_validation() -> None:
    chunk = _retrieved_chunk("c1", score=6.0)
    uncited = LLMResponse(
        content=json.dumps({"answer": "60 seconds.", "refused": False, "citations": []}),
        prompt_tokens=100,
        completion_tokens=20,
    )
    fake_llm = FakeLLMClient([uncited, uncited])
    generator = GroundedGenerator(llm_client=fake_llm, config=_default_gen_config())

    result = generator.generate("What is the TTL?", [chunk])

    assert result.refused
    assert result.refusal_reason == "citation_validation_failed"
    assert result.attempts == 2


def test_openai_client_requires_api_key_and_model() -> None:
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        OpenAILLMClient(base_url="https://api.openai.com/v1", api_key="", model="gpt-4.1-mini")

    with pytest.raises(ValueError, match="LLM_MODEL"):
        OpenAILLMClient(base_url="https://api.openai.com/v1", api_key="test-key", model="")
