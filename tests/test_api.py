"""Offline FastAPI endpoint tests for GET /health and POST /ask."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from shutil import copyfile

import pytest
from fastapi.testclient import TestClient

from askdocs.api.main import AskService, create_app
from askdocs.api.schemas import HealthResponse
from askdocs.config import GenerationConfig, RetrievalConfig, Settings
from askdocs.generation.citations import GroundedGenerator
from askdocs.generation.llm import LLMMessage, LLMResponse
from askdocs.ingest.chunking import Chunk
from askdocs.retrieval.fusion import RetrievedChunk
from askdocs.retrieval.pipeline import RetrievalPipeline


class _StubRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    def retrieve(self, query: str, top_n: int) -> list[RetrievedChunk]:
        return self._chunks[:top_n]


class _StubReranker:
    def __init__(self, score: float) -> None:
        self._score = score

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        out = [
            RetrievedChunk(chunk=item.chunk, score=self._score, source_stage="rerank")
            for item in candidates
        ]
        return out if top_k is None else out[:top_k]


class _StubLLM:
    def __init__(self, response: LLMResponse) -> None:
        self._response = response

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool = True,
    ) -> LLMResponse:
        return self._response


def _build_test_service(*, rerank_score: float = 6.0) -> AskService:
    text = "The default prompt cache TTL is 60 seconds in Langfuse SDKs."
    chunk = Chunk(
        chunk_id="chunk_ttl_01",
        doc="langfuse/prompt-management/features/caching.mdx",
        source="langfuse",
        heading_path="Caching",
        text=text,
        start_char=0,
        end_char=len(text),
        token_count=11,
    )
    retrieved = [RetrievedChunk(chunk=chunk, score=1.0, source_stage="bm25")]
    pipeline = RetrievalPipeline(
        bm25_retriever=_StubRetriever(retrieved),
        dense_retriever=_StubRetriever(retrieved),
        config=RetrievalConfig(bm25_top_n=5, dense_top_n=5, fusion_top_m=5, top_k=5, rrf_k=60),
        reranker=_StubReranker(score=rerank_score),
    )
    llm = _StubLLM(
        LLMResponse(
            content=json.dumps(
                {
                    "answer": "The default prompt cache TTL is 60 seconds.",
                    "refused": False,
                    "citations": [
                        {
                            "chunk_id": "chunk_ttl_01",
                            "quote": "The default prompt cache TTL is 60 seconds in Langfuse SDKs.",
                        }
                    ],
                }
            ),
            prompt_tokens=120,
            completion_tokens=40,
            model="fake-model",
        )
    )
    generator = GroundedGenerator(
        llm_client=llm,
        config=GenerationConfig(min_rerank_score=2.0),
        price_input_per_m=0.50,
        price_output_per_m=1.50,
    )
    return AskService(
        pipeline=pipeline,
        generator=generator,
        health_probe=lambda: HealthResponse(
            status="ok",
            qdrant_ok=True,
            bm25_loaded=True,
            reranker_loaded=True,
            llm_configured=True,
        ),
    )


def test_health_endpoint_returns_ok() -> None:
    app = create_app(service=_build_test_service())
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "status": "ok",
        "qdrant_ok": True,
        "bm25_loaded": True,
        "reranker_loaded": True,
        "llm_configured": True,
    }


def test_ask_endpoint_returns_cited_response_schema() -> None:
    app = create_app(service=_build_test_service(rerank_score=6.0))
    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "What is the cache TTL?", "top_k": 5})

    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert "60 seconds" in body["answer"]
    assert body["citations"] == [
        {
            "doc": "langfuse/prompt-management/features/caching.mdx",
            "chunk_id": "chunk_ttl_01",
            "quote": "The default prompt cache TTL is 60 seconds in Langfuse SDKs.",
        }
    ]
    assert isinstance(body["trace_id"], str) and len(body["trace_id"]) == 32
    assert isinstance(body["latency_ms"], int) and body["latency_ms"] >= 0
    assert body["usage"]["prompt_tokens"] == 120
    assert body["usage"]["completion_tokens"] == 40
    assert body["usage"]["cost_usd"] > 0.0


def test_ask_endpoint_returns_refusal_when_confidence_is_low() -> None:
    app = create_app(service=_build_test_service(rerank_score=-1.5))
    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "Does Ragas support Golang?"})

    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is True
    assert body["citations"] == []
    assert body["usage"]["prompt_tokens"] == 0
    assert body["usage"]["completion_tokens"] == 0


def test_ask_endpoint_validates_request_payload() -> None:
    app = create_app(service=_build_test_service())
    with TestClient(app) as client:
        assert client.post("/ask", json={"question": "   "}).status_code == 422
        assert client.post("/ask", json={"question": "Valid?", "top_k": 0}).status_code == 422
        assert client.post("/ask", json={"question": "Valid?", "top_k": 21}).status_code == 422


def test_demo_page_serves_html_at_root() -> None:
    app = create_app(service=_build_test_service())
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    assert "Ask My Docs" in html
    assert "/ask" in html
    assert "/health" in html
    assert 'value="5"' in html
    assert "https://cdn." not in html
    assert "fonts.googleapis.com" not in html


def test_demo_page_respects_custom_settings_top_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "config").mkdir()
    copyfile(root / "config/app.yaml", tmp_path / "config/app.yaml")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RETRIEVAL__TOP_K", "7")

    custom_settings = Settings()
    app = create_app(service=_build_test_service(), settings=custom_settings)
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert 'value="7"' in response.text


def test_demo_route_excluded_from_openapi_schema() -> None:
    app = create_app(service=_build_test_service())
    with TestClient(app) as client:
        schema = client.get("/openapi.json").json()

    paths = schema["paths"]
    assert "/health" in paths
    assert "/ask" in paths
    assert "/" not in paths
