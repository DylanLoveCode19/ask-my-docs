"""Offline unit tests for M5 observability: tracing, stage spans, and request logging."""

from __future__ import annotations

import contextvars
import json
import logging
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from shutil import copyfile
from typing import Any

import pytest
from fastapi.testclient import TestClient

from askdocs.api.main import AskService, create_app
from askdocs.api.schemas import HealthResponse
from askdocs.config import GenerationConfig, RetrievalConfig, Settings
from askdocs.evals.run_eval import run_generation_eval
from askdocs.generation.citations import GroundedGenerator
from askdocs.generation.llm import LLMMessage, LLMResponse
from askdocs.ingest.chunking import Chunk
from askdocs.obs import (
    LangfuseTracer,
    NoopTracer,
    RequestLogRecord,
    SpanHandle,
    build_tracer,
    log_ask_request,
)
from askdocs.retrieval.fusion import RetrievedChunk
from askdocs.retrieval.pipeline import RetrievalPipeline

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class RecordedObservation:
    """In-memory observation recorded by RecordingTracer for assertions."""

    kind: str
    name: str
    trace_id: str
    model: str = ""
    input: Any = None
    output: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    usage_details: dict[str, int] | None = None
    cost_details: dict[str, float] | None = None


class _RecordingHandle:
    def __init__(self, obs: RecordedObservation) -> None:
        self._obs = obs

    @property
    def trace_id(self) -> str:
        return self._obs.trace_id

    def update(
        self,
        *,
        input: Any = None,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
        usage_details: Mapping[str, int] | None = None,
        cost_details: Mapping[str, float] | None = None,
        model: str | None = None,
        level: str | None = None,
        status_message: str | None = None,
    ) -> None:
        del level, status_message
        if input is not None:
            self._obs.input = input
        if output is not None:
            self._obs.output = output
        if metadata is not None:
            self._obs.metadata.update(dict(metadata))
        if usage_details is not None:
            self._obs.usage_details = dict(usage_details)
        if cost_details is not None:
            self._obs.cost_details = dict(cost_details)
        if model is not None:
            self._obs.model = model


class RecordingTracer:
    """Thread-safe in-memory Tracer implementation for offline pipeline tests."""

    def __init__(self, fixed_trace_id: str = "a" * 32) -> None:
        self._fixed_trace_id = fixed_trace_id
        self._trace_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            "recording_trace_id", default=None
        )
        self.observations: list[RecordedObservation] = []
        self.scores: list[dict[str, Any]] = []
        self.flushed: int = 0
        self.shut_down: int = 0

    @contextmanager
    def start_trace(
        self,
        name: str,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        obs = RecordedObservation(
            kind="trace",
            name=name,
            trace_id=self._fixed_trace_id,
            input=input,
            metadata=dict(metadata) if metadata else {},
        )
        self.observations.append(obs)
        token = self._trace_var.set(self._fixed_trace_id)
        try:
            yield _RecordingHandle(obs)
        finally:
            self._trace_var.reset(token)

    @contextmanager
    def start_span(
        self,
        name: str,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        trace_id = self._trace_var.get() or "unattached"
        obs = RecordedObservation(
            kind="span",
            name=name,
            trace_id=trace_id,
            input=input,
            metadata=dict(metadata) if metadata else {},
        )
        self.observations.append(obs)
        yield _RecordingHandle(obs)

    @contextmanager
    def start_generation(
        self,
        name: str,
        *,
        model: str = "",
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        trace_id = self._trace_var.get() or "unattached"
        obs = RecordedObservation(
            kind="generation",
            name=name,
            trace_id=trace_id,
            model=model,
            input=input,
            metadata=dict(metadata) if metadata else {},
        )
        self.observations.append(obs)
        yield _RecordingHandle(obs)

    def score_trace(
        self,
        trace_id: str,
        *,
        name: str,
        value: float,
        comment: str | None = None,
    ) -> None:
        self.scores.append(
            {"trace_id": trace_id, "name": name, "value": value, "comment": comment}
        )

    def flush(self) -> None:
        self.flushed += 1

    def shutdown(self) -> None:
        self.shut_down += 1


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


class _SequenceLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def complete(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool = True,
    ) -> LLMResponse:
        del messages, temperature, max_tokens, json_mode
        resp = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return resp


def _sample_chunk() -> Chunk:
    text = "The default prompt cache TTL is 60 seconds in Langfuse SDKs."
    return Chunk(
        chunk_id="chunk_ttl_01",
        doc="langfuse/prompt-management/features/caching.mdx",
        source="langfuse",
        heading_path="Caching",
        text=text,
        start_char=0,
        end_char=len(text),
        token_count=11,
    )


def _valid_llm_response() -> LLMResponse:
    return LLMResponse(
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
        prompt_tokens=150,
        completion_tokens=50,
        model="fake-gemini",
    )


def test_noop_tracer_propagates_trace_id_across_spans_and_threads() -> None:
    tracer = NoopTracer()
    with tracer.start_trace("ask", input={"question": "test"}) as root:
        assert len(root.trace_id) == 32
        with tracer.start_span("child") as child:
            assert child.trace_id == root.trace_id

        def _worker() -> str:
            with tracer.start_span("thread_child") as thread_span:
                return thread_span.trace_id

        ctx = contextvars.copy_context()
        with ThreadPoolExecutor(max_workers=1) as pool:
            worker_trace_id = pool.submit(ctx.run, _worker).result()

        assert worker_trace_id == root.trace_id

    tracer.score_trace(root.trace_id, name="citation_valid", value=1.0)
    tracer.flush()
    tracer.shutdown()


def test_build_tracer_returns_noop_when_missing_keys_or_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config").mkdir()
    copyfile(ROOT / "config/app.yaml", tmp_path / "config/app.yaml")
    monkeypatch.chdir(tmp_path)
    for key in (
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "LANGFUSE_BASE_URL",
        "OBSERVABILITY__ENABLED",
    ):
        monkeypatch.delenv(key, raising=False)

    settings_no_keys = Settings()
    assert isinstance(build_tracer(settings_no_keys), NoopTracer)

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("OBSERVABILITY__ENABLED", "false")
    settings_disabled = Settings()
    assert isinstance(build_tracer(settings_disabled), NoopTracer)


def test_langfuse_tracer_delegates_to_sdk_client_and_handles_errors() -> None:
    calls: list[dict[str, Any]] = []

    class FakeObservation:
        def __init__(self, trace_id: str, record: dict[str, Any]) -> None:
            self.trace_id = trace_id
            self._record = record

        def update(self, **kwargs: Any) -> FakeObservation:
            self._record["updates"].append(kwargs)
            return self

    class FakeLangfuseClient:
        def __init__(self, *, should_fail_update: bool = False) -> None:
            self.should_fail_update = should_fail_update
            self.scores: list[dict[str, Any]] = []
            self.flushed = 0
            self.shut_down = 0

        @contextmanager
        def start_as_current_observation(self, **kwargs: Any) -> Iterator[FakeObservation]:
            rec: dict[str, Any] = {"start": kwargs, "updates": []}
            calls.append(rec)
            obs = FakeObservation("b" * 32, rec)
            if self.should_fail_update:

                def _boom(**_: Any) -> FakeObservation:
                    raise RuntimeError("network hiccup")

                obs.update = _boom  # type: ignore[method-assign]
            yield obs

        def create_score(self, **kwargs: Any) -> None:
            self.scores.append(kwargs)

        def flush(self) -> None:
            self.flushed += 1

        def shutdown(self) -> None:
            self.shut_down += 1

    fake_client = FakeLangfuseClient()
    tracer = LangfuseTracer(client=fake_client)

    with tracer.start_trace("ask", input={"question": "hi"}) as root:
        assert root.trace_id == "b" * 32
        with tracer.start_span("retrieve_bm25", input={"query": "hi"}) as span:
            span.update(output={"hit_count": 3}, metadata={"latency_ms": 1.2})
        with tracer.start_generation("generate", model="gemini", input="msgs") as gen:
            gen.update(
                output="{}",
                usage_details={"input": 10, "output": 5, "total": 15},
                cost_details={"input": 0.001, "output": 0.002, "total": 0.003},
            )
        root.update(output={"refused": False})

    tracer.score_trace("b" * 32, name="citation_valid", value=1.0, comment="ok")
    tracer.flush()
    tracer.shutdown()

    assert [c["start"]["name"] for c in calls] == ["ask", "retrieve_bm25", "generate"]
    assert [c["start"]["as_type"] for c in calls] == ["span", "span", "generation"]
    gen_update = calls[2]["updates"][0]
    assert gen_update["usage_details"] == {"input": 10, "output": 5, "total": 15}
    assert gen_update["cost_details"] == {"input": 0.001, "output": 0.002, "total": 0.003}
    assert fake_client.scores == [
        {
            "trace_id": "b" * 32,
            "name": "citation_valid",
            "value": 1.0,
            "comment": "ok",
            "data_type": "NUMERIC",
        }
    ]
    assert fake_client.flushed == 1
    assert fake_client.shut_down == 1

    # Defensive behavior: update exceptions do not escape tracing wrapper.
    failing_tracer = LangfuseTracer(client=FakeLangfuseClient(should_fail_update=True))
    with failing_tracer.start_trace("ask") as failing_root:
        failing_root.update(output={"refused": False})


def test_ask_service_emits_all_six_spec_spans_and_logs_metrics(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tracer = RecordingTracer(fixed_trace_id="1" * 32)
    chunk = _sample_chunk()
    retrieved = [RetrievedChunk(chunk=chunk, score=1.0, source_stage="bm25")]
    pipeline = RetrievalPipeline(
        bm25_retriever=_StubRetriever(retrieved),
        dense_retriever=_StubRetriever(retrieved),
        config=RetrievalConfig(bm25_top_n=5, dense_top_n=5, fusion_top_m=5, top_k=5, rrf_k=60),
        reranker=_StubReranker(score=6.5),
        tracer=tracer,
    )
    generator = GroundedGenerator(
        llm_client=_SequenceLLM([_valid_llm_response()]),
        config=GenerationConfig(min_rerank_score=2.0),
        price_input_per_m=1.0,
        price_output_per_m=2.0,
        tracer=tracer,
    )
    service = AskService(
        pipeline=pipeline,
        generator=generator,
        tracer=tracer,
        flush_on_request=True,
        health_probe=lambda: HealthResponse(
            status="ok",
            qdrant_ok=True,
            bm25_loaded=True,
            reranker_loaded=True,
            llm_configured=True,
        ),
    )

    app = create_app(service=service)
    with caplog.at_level(logging.INFO, logger="askdocs.requests"):
        with TestClient(app) as client:
            response = client.post("/ask", json={"question": "What is the cache TTL?", "top_k": 5})

    assert response.status_code == 200
    body = response.json()
    assert body["trace_id"] == "1" * 32
    assert body["refused"] is False
    assert tracer.flushed == 1

    names = [obs.name for obs in tracer.observations]
    assert names[0] == "ask"
    assert set(names[1:]) == {
        "retrieve_bm25",
        "retrieve_dense",
        "fuse",
        "rerank",
        "generate",
        "validate_citations",
    }
    # Every child span (including parallel threads) inherited the root trace_id.
    assert all(obs.trace_id == "1" * 32 for obs in tracer.observations)

    gen_obs = next(obs for obs in tracer.observations if obs.name == "generate")
    assert gen_obs.kind == "generation"
    assert gen_obs.model == "fake-gemini"
    assert gen_obs.usage_details == {"input": 150, "output": 50, "total": 200}
    assert gen_obs.cost_details is not None
    assert gen_obs.cost_details["total"] == pytest.approx(0.00025)

    assert len(caplog.records) == 1
    payload = json.loads(caplog.records[0].getMessage())
    assert payload["event"] == "ask_request"
    assert payload["trace_id"] == "1" * 32
    assert payload["prompt_tokens"] == 150
    assert payload["completion_tokens"] == 50
    assert payload["cost_usd"] == pytest.approx(0.00025)
    for field_name in ("bm25_ms", "dense_ms", "fuse_ms", "rerank_ms", "generate_ms", "validate_ms"):
        assert field_name in payload


def test_ask_service_records_retry_and_low_confidence_spans() -> None:
    chunk = _sample_chunk()
    retrieved = [RetrievedChunk(chunk=chunk, score=1.0, source_stage="bm25")]

    # Case 1: corrective retry produces two generate + two validate_citations spans.
    retry_tracer = RecordingTracer(fixed_trace_id="2" * 32)
    bad_response = LLMResponse(
        content=json.dumps(
            {
                "answer": "Invalid citation.",
                "refused": False,
                "citations": [{"chunk_id": "unknown_id", "quote": "Some fabricated quote here."}],
            }
        ),
        prompt_tokens=100,
        completion_tokens=20,
        model="fake-gemini",
    )
    retry_pipeline = RetrievalPipeline(
        bm25_retriever=_StubRetriever(retrieved),
        dense_retriever=_StubRetriever(retrieved),
        config=RetrievalConfig(bm25_top_n=5, dense_top_n=5, fusion_top_m=5, top_k=5, rrf_k=60),
        reranker=_StubReranker(score=5.0),
        tracer=retry_tracer,
    )
    retry_generator = GroundedGenerator(
        llm_client=_SequenceLLM([bad_response, _valid_llm_response()]),
        config=GenerationConfig(min_rerank_score=2.0, max_retries=1),
        price_input_per_m=1.0,
        price_output_per_m=2.0,
        tracer=retry_tracer,
    )
    retry_service = AskService(
        pipeline=retry_pipeline, generator=retry_generator, tracer=retry_tracer
    )
    with TestClient(create_app(service=retry_service)) as client:
        resp = client.post("/ask", json={"question": "What is the cache TTL?"})
    assert resp.status_code == 200
    assert resp.json()["refused"] is False
    assert [obs.name for obs in retry_tracer.observations].count("generate") == 2
    assert [obs.name for obs in retry_tracer.observations].count("validate_citations") == 2

    # Case 2: low-confidence refusal emits retrieval spans only (0 generation spans, 0 tokens).
    refusal_tracer = RecordingTracer(fixed_trace_id="3" * 32)
    refusal_pipeline = RetrievalPipeline(
        bm25_retriever=_StubRetriever(retrieved),
        dense_retriever=_StubRetriever(retrieved),
        config=RetrievalConfig(bm25_top_n=5, dense_top_n=5, fusion_top_m=5, top_k=5, rrf_k=60),
        reranker=_StubReranker(score=-2.0),
        tracer=refusal_tracer,
    )
    refusal_generator = GroundedGenerator(
        llm_client=_SequenceLLM([_valid_llm_response()]),
        config=GenerationConfig(min_rerank_score=2.0),
        tracer=refusal_tracer,
    )
    refusal_service = AskService(
        pipeline=refusal_pipeline, generator=refusal_generator, tracer=refusal_tracer
    )
    with TestClient(create_app(service=refusal_service)) as client:
        resp = client.post("/ask", json={"question": "Does Ragas support Go?"})
    assert resp.status_code == 200
    assert resp.json()["refused"] is True
    assert resp.json()["trace_id"] == "3" * 32
    refusal_names = [obs.name for obs in refusal_tracer.observations]
    assert "generate" not in refusal_names
    assert "validate_citations" not in refusal_names
    assert set(refusal_names) == {"ask", "retrieve_bm25", "retrieve_dense", "fuse", "rerank"}


def test_log_ask_request_emits_structured_json(caplog: pytest.LogCaptureFixture) -> None:
    record = RequestLogRecord(
        trace_id="9" * 32,
        question_chars=24,
        top_k=5,
        refused=False,
        refusal_reason=None,
        citation_count=1,
        attempts=1,
        latency_ms=420,
        bm25_ms=1.0,
        dense_ms=8.0,
        fuse_ms=0.1,
        rerank_ms=200.0,
        generate_ms=210.0,
        validate_ms=0.5,
        prompt_tokens=100,
        completion_tokens=40,
        cost_usd=0.00018,
    )
    with caplog.at_level(logging.INFO, logger="askdocs.requests"):
        log_ask_request(record)

    assert len(caplog.records) == 1
    parsed = json.loads(caplog.records[0].getMessage())
    assert parsed["trace_id"] == "9" * 32
    assert parsed["latency_ms"] == 420
    assert parsed["cost_usd"] == pytest.approx(0.00018)


def test_run_generation_eval_attaches_deterministic_scores_when_traced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config").mkdir()
    copyfile(ROOT / "config/app.yaml", tmp_path / "config/app.yaml")
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "q1",
                        "question": "What is cache TTL?",
                        "answerable": True,
                        "gold_docs": ["langfuse/prompt-management/features/caching.mdx"],
                        "reference_answer": "60 seconds",
                        "tags": ["langfuse"],
                    }
                ),
                json.dumps(
                    {
                        "id": "u1",
                        "question": "Does Ragas support Go?",
                        "answerable": False,
                        "gold_docs": [],
                        "reference_answer": "",
                        "tags": ["unanswerable"],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVAL__GOLDEN_PATH", str(golden))
    settings = Settings()

    tracer = RecordingTracer(fixed_trace_id="4" * 32)
    chunk = _sample_chunk()
    retrieved = [RetrievedChunk(chunk=chunk, score=1.0, source_stage="bm25")]

    class _QuestionAwareReranker:
        def rerank(
            self,
            query: str,
            candidates: Sequence[RetrievedChunk],
            *,
            top_k: int | None = None,
        ) -> list[RetrievedChunk]:
            score = 6.0 if "TTL" in query else -1.0
            out = [
                RetrievedChunk(chunk=item.chunk, score=score, source_stage="rerank")
                for item in candidates
            ]
            return out if top_k is None else out[:top_k]

    pipeline = RetrievalPipeline(
        bm25_retriever=_StubRetriever(retrieved),
        dense_retriever=_StubRetriever(retrieved),
        config=RetrievalConfig(bm25_top_n=5, dense_top_n=5, fusion_top_m=5, top_k=5, rrf_k=60),
        reranker=_QuestionAwareReranker(),
        tracer=tracer,
    )

    summary = run_generation_eval(
        settings,
        pipeline=pipeline,
        llm_client=_SequenceLLM([_valid_llm_response()]),
        tracer=tracer,
        enable_tracing=True,
    )

    assert summary.citation_validity_rate == pytest.approx(1.0)
    assert summary.refusal_accuracy == pytest.approx(1.0)
    assert tracer.flushed == 1
    score_names = [s["name"] for s in tracer.scores]
    assert score_names == ["citation_valid", "citation_valid", "refusal_correct"]
    assert all(s["value"] == 1.0 for s in tracer.scores)
