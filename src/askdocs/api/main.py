"""FastAPI application providing POST /ask and GET /health (M4)."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Protocol

from fastapi import FastAPI
from qdrant_client import QdrantClient

from askdocs.api.schemas import (
    AskRequest,
    AskResponse,
    CitationResponse,
    HealthResponse,
    UsageResponse,
)
from askdocs.config import Settings
from askdocs.generation.citations import GroundedGenerator
from askdocs.generation.llm import OpenAILLMClient
from askdocs.retrieval.pipeline import RetrievalPipeline, build_retrieval_pipeline


class AskServiceProtocol(Protocol):
    """Service interface behind the FastAPI routes (swappable in tests)."""

    def ask(self, request: AskRequest) -> AskResponse:
        """Answer a question with hybrid+rerank retrieval and enforced citations."""
        ...

    def health(self) -> HealthResponse:
        """Return readiness status for retrieval and LLM dependencies."""
        ...


class AskService:
    """Coordinates hybrid+rerank retrieval and grounded generation for /ask."""

    def __init__(
        self,
        *,
        pipeline: RetrievalPipeline,
        generator: GroundedGenerator,
        health_probe: Callable[[], HealthResponse] | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._generator = generator
        self._health_probe = health_probe

    def ask(self, request: AskRequest) -> AskResponse:
        """Retrieve, rerank, generate, and validate citations for one user question."""
        started = time.perf_counter()
        trace_id = uuid.uuid4().hex
        retrieval = self._pipeline.retrieve(
            request.question,
            mode="hybrid+rerank",
            top_k=request.top_k,
        )
        generation = self._generator.generate(request.question, retrieval.chunks)
        latency_ms = int(round((time.perf_counter() - started) * 1000.0))

        return AskResponse(
            answer=generation.answer,
            citations=[
                CitationResponse(
                    doc=citation.doc,
                    chunk_id=citation.chunk_id,
                    quote=citation.quote,
                )
                for citation in generation.citations
            ],
            refused=generation.refused,
            trace_id=trace_id,
            latency_ms=latency_ms,
            usage=UsageResponse(
                prompt_tokens=generation.usage.prompt_tokens,
                completion_tokens=generation.usage.completion_tokens,
                cost_usd=generation.usage.cost_usd,
            ),
        )

    def health(self) -> HealthResponse:
        """Report component health using an injected probe or pipeline state."""
        if self._health_probe is not None:
            return self._health_probe()
        return HealthResponse(
            status="ok",
            qdrant_ok=True,
            bm25_loaded=True,
            reranker_loaded=self._pipeline.has_reranker,
            llm_configured=True,
        )


def build_ask_service(settings: Settings) -> tuple[AskService, QdrantClient | None]:
    """Build production AskService from runtime Settings.

    Returns (service, owned_qdrant_client) so the FastAPI lifespan can close Qdrant cleanly.
    """
    pipeline, owned_client = build_retrieval_pipeline(settings, enable_reranker=True)
    llm_client = OpenAILLMClient.from_settings(settings)
    generator = GroundedGenerator(
        llm_client=llm_client,
        config=settings.generation,
        price_input_per_m=settings.llm_price_input_per_m,
        price_output_per_m=settings.llm_price_output_per_m,
    )

    def _probe_health() -> HealthResponse:
        qdrant_ok = False
        if owned_client is not None:
            try:
                qdrant_ok = bool(owned_client.collection_exists(settings.ingest.qdrant_collection))
            except Exception:
                qdrant_ok = False
        has_key = bool(settings.llm_api_key.get_secret_value().strip())
        llm_ok = has_key and bool(settings.llm_model.strip())
        reranker_ok = pipeline.has_reranker
        status = "ok" if (qdrant_ok and reranker_ok and llm_ok) else "degraded"
        return HealthResponse(
            status=status,
            qdrant_ok=qdrant_ok,
            bm25_loaded=True,
            reranker_loaded=reranker_ok,
            llm_configured=llm_ok,
        )

    service = AskService(
        pipeline=pipeline,
        generator=generator,
        health_probe=_probe_health,
    )
    return service, owned_client


def create_app(
    *,
    service: AskServiceProtocol | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create the Ask My Docs FastAPI application with lazy or injected dependencies."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        owned_client: QdrantClient | None = None
        if service is not None:
            application.state.service = service
        else:
            active_settings = settings or Settings()
            built_service, owned_client = build_ask_service(active_settings)
            application.state.service = built_service
        try:
            yield
        finally:
            if owned_client is not None:
                owned_client.close()

    application = FastAPI(title="Ask My Docs", lifespan=lifespan)

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        active_service: AskServiceProtocol = application.state.service
        return active_service.health()

    @application.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        active_service: AskServiceProtocol = application.state.service
        return active_service.ask(request)

    return application


app = create_app()
