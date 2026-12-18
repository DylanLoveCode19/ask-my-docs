"""OpenAI-compatible LLM interface and client (M4)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)
from pydantic import BaseModel, ConfigDict

from askdocs.config import Settings


class LLMMessage(BaseModel):
    """A single chat message sent to an OpenAI-compatible LLM."""

    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str


class TokenUsage(BaseModel):
    """Aggregated token counts and computed USD cost."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class LLMResponse(BaseModel):
    """Raw completion content and reported token counts from an LLM call."""

    model_config = ConfigDict(frozen=True)

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


class LLMClient(Protocol):
    """Protocol for OpenAI-compatible chat completion clients (faked in tests)."""

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool = True,
    ) -> LLMResponse:
        """Execute a chat completion request and return raw text + token usage."""
        ...


def _to_openai_messages(messages: Sequence[LLMMessage]) -> list[ChatCompletionMessageParam]:
    converted: list[ChatCompletionMessageParam] = []
    for msg in messages:
        if msg.role == "system":
            converted.append(
                ChatCompletionSystemMessageParam(role="system", content=msg.content)
            )
        elif msg.role == "assistant":
            converted.append(
                ChatCompletionAssistantMessageParam(role="assistant", content=msg.content)
            )
        else:
            converted.append(ChatCompletionUserMessageParam(role="user", content=msg.content))
    return converted


class OpenAILLMClient:
    """OpenAI-compatible chat completion client configured via environment variables."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 30.0,
        api_max_retries: int = 5,
    ) -> None:
        if not api_key.strip():
            raise ValueError("LLM_API_KEY must be set in .env or environment variables")
        if not model.strip():
            raise ValueError("LLM_MODEL must be set in .env or environment variables")
        self._model = model.strip()
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url.strip() or None,
            timeout=timeout_s,
            max_retries=api_max_retries,
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> OpenAILLMClient:
        """Instantiate an OpenAILLMClient for generation from runtime Settings."""
        return cls(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key.get_secret_value(),
            model=settings.llm_model,
            timeout_s=settings.generation.timeout_s,
            api_max_retries=settings.generation.api_max_retries,
        )

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool = True,
    ) -> LLMResponse:
        """Call chat.completions.create and return text plus reported token usage."""
        openai_messages = _to_openai_messages(messages)
        if json_mode:
            completion = self._client.chat.completions.create(
                model=self._model,
                messages=openai_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
        else:
            completion = self._client.chat.completions.create(
                model=self._model,
                messages=openai_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        content = completion.choices[0].message.content if completion.choices else ""
        usage = completion.usage
        return LLMResponse(
            content=content or "",
            prompt_tokens=int(usage.prompt_tokens) if usage is not None else 0,
            completion_tokens=int(usage.completion_tokens) if usage is not None else 0,
            model=completion.model or self._model,
        )
