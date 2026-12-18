"""Ragas LLM-judged evaluation runner with disk caching and max-samples cap (M6)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from askdocs.config import Settings
from askdocs.ingest.indexer import Embedder, FastEmbedder


class RagasSample(BaseModel):
    """Single answerable question input for Ragas evaluation."""

    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    answer: str
    contexts: list[str]
    reference_answer: str


class RagasSampleScore(BaseModel):
    """Per-sample Ragas faithfulness, answer relevancy, and context precision scores."""

    model_config = ConfigDict(frozen=True)

    id: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    cached: bool = False


class RagasEvalSummary(BaseModel):
    """Aggregate Ragas scores and disk-cache accounting across evaluated samples."""

    model_config = ConfigDict(frozen=True)

    num_samples: int
    cache_hits: int
    cache_misses: int
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    per_sample: list[RagasSampleScore] = Field(default_factory=list)


class RagasScorer(Protocol):
    """Swappable scorer interface behind Ragas (faked in offline unit tests)."""

    def score_sample(self, sample: RagasSample) -> RagasSampleScore:
        """Score faithfulness, answer relevancy, and context precision for one sample."""
        ...


class EvalDiskCache:
    """JSON disk cache keyed by stable SHA-256 hashes of (namespace, payload)."""

    def __init__(self, cache_dir: Path) -> None:
        self._dir = cache_dir

    @staticmethod
    def make_key(namespace: str, payload: dict[str, Any]) -> str:
        """Build a deterministic cache key from namespace and JSON-serializable payload."""
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()[:24]
        return f"{namespace}_{digest}"

    def _path_for(self, key: str) -> Path:
        return self._dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """Read a cached JSON object if present and valid, else return None."""
        path = self._path_for(key)
        if not path.exists():
            return None
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return loaded if isinstance(loaded, dict) else None

    def put(self, key: str, value: dict[str, Any]) -> None:
        """Atomically persist a JSON object under key."""
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._path_for(key)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)


def _clamp_score(raw: Any) -> float:
    """Coerce Ragas metric output to a finite float in [0.0, 1.0]."""
    value = float(getattr(raw, "value", raw))
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return max(0.0, min(1.0, value))


class LiveRagasScorer:
    """Ragas v0.4 scorer using an OpenAI-compatible judge LLM and local FastEmbedder."""

    def __init__(
        self,
        *,
        judge_base_url: str,
        judge_api_key: str,
        judge_model: str,
        embedder: Embedder,
        timeout_s: float = 60.0,
        max_retries: int = 5,
    ) -> None:
        if not judge_api_key.strip():
            raise ValueError("JUDGE_API_KEY must be set in .env or environment variables")
        if not judge_model.strip():
            raise ValueError("JUDGE_MODEL must be set in .env or environment variables")
        self._base_url = judge_base_url.strip() or None
        self._api_key = judge_api_key
        self._model = judge_model.strip()
        self._embedder = embedder
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._ragas_embeddings: Any = None

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
    ) -> LiveRagasScorer:
        """Build a LiveRagasScorer from runtime Settings and optional shared Embedder."""
        active_embedder = embedder or FastEmbedder(settings.models.embedding)
        return cls(
            judge_base_url=settings.judge_base_url,
            judge_api_key=settings.judge_api_key.get_secret_value(),
            judge_model=settings.judge_model,
            embedder=active_embedder,
            timeout_s=settings.eval.judge_timeout_s,
            max_retries=settings.eval.judge_max_retries,
        )

    def _get_ragas_embeddings(self) -> Any:
        if self._ragas_embeddings is not None:
            return self._ragas_embeddings

        from ragas.embeddings.base import BaseRagasEmbedding

        embedder = self._embedder

        class _LocalFastEmbedAdapter(BaseRagasEmbedding):
            def embed_text(self, text: str, **kwargs: Any) -> list[float]:
                del kwargs
                return embedder.embed_query(text)

            async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
                del kwargs
                return await asyncio.to_thread(embedder.embed_query, text)

            def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
                del kwargs
                return embedder.embed_documents(texts)

            async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
                del kwargs
                return await asyncio.to_thread(embedder.embed_documents, texts)

        self._ragas_embeddings = _LocalFastEmbedAdapter()
        return self._ragas_embeddings

    async def _score_async(self, sample: RagasSample) -> RagasSampleScore:
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecision,
            Faithfulness,
        )

        ragas_embeddings = self._get_ragas_embeddings()
        async with AsyncOpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=self._timeout_s,
            max_retries=self._max_retries,
        ) as client:
            eval_llm = llm_factory(self._model, provider="openai", client=client)
            faith_metric = Faithfulness(llm=eval_llm)
            relev_metric = AnswerRelevancy(llm=eval_llm, embeddings=ragas_embeddings)
            prec_metric = ContextPrecision(llm=eval_llm)

            faith_res, relev_res, prec_res = await asyncio.gather(
                faith_metric.ascore(
                    user_input=sample.question,
                    response=sample.answer,
                    retrieved_contexts=sample.contexts,
                ),
                relev_metric.ascore(
                    user_input=sample.question,
                    response=sample.answer,
                ),
                prec_metric.ascore(
                    user_input=sample.question,
                    reference=sample.reference_answer,
                    retrieved_contexts=sample.contexts,
                ),
            )

        return RagasSampleScore(
            id=sample.id,
            faithfulness=_clamp_score(faith_res),
            answer_relevancy=_clamp_score(relev_res),
            context_precision=_clamp_score(prec_res),
            cached=False,
        )

    def score_sample(self, sample: RagasSample) -> RagasSampleScore:
        """Score one sample via Ragas async metrics and return clamped [0, 1] scores."""
        return asyncio.run(self._score_async(sample))


def _ragas_cache_key(sample: RagasSample, config_hash: str) -> str:
    return EvalDiskCache.make_key(
        "ragas",
        {
            "id": sample.id,
            "question": sample.question,
            "answer": sample.answer,
            "contexts": sample.contexts,
            "reference_answer": sample.reference_answer,
            "config_hash": config_hash,
        },
    )


def run_ragas_eval(
    samples: Sequence[RagasSample],
    *,
    scorer: RagasScorer,
    cache: EvalDiskCache | None = None,
    config_hash: str = "",
    max_samples: int | None = None,
) -> RagasEvalSummary:
    """Run Ragas evaluation with deterministic max_samples capping and optional disk caching."""
    ordered = sorted(samples, key=lambda item: item.id)
    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        ordered = ordered[:max_samples]

    if not ordered:
        return RagasEvalSummary(
            num_samples=0,
            cache_hits=0,
            cache_misses=0,
            faithfulness=0.0,
            answer_relevancy=0.0,
            context_precision=0.0,
            per_sample=[],
        )

    scored: list[RagasSampleScore] = []
    cache_hits = 0
    cache_misses = 0

    for sample in ordered:
        key = _ragas_cache_key(sample, config_hash) if cache is not None else ""
        cached_raw = cache.get(key) if (cache is not None and key) else None
        if cached_raw is not None:
            score = RagasSampleScore.model_validate({**cached_raw, "cached": True})
            cache_hits += 1
        else:
            score = scorer.score_sample(sample)
            cache_misses += 1
            if cache is not None and key:
                cache.put(key, score.model_dump(exclude={"cached"}))
        scored.append(score)

    n = len(scored)
    return RagasEvalSummary(
        num_samples=n,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        faithfulness=sum(s.faithfulness for s in scored) / n,
        answer_relevancy=sum(s.answer_relevancy for s in scored) / n,
        context_precision=sum(s.context_precision for s in scored) / n,
        per_sample=scored,
    )
