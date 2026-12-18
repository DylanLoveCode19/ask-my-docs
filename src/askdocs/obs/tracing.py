"""Langfuse tracing adapter and zero-network NoopTracer fallback (M5)."""

from __future__ import annotations

import contextvars
import logging
import uuid
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from typing import Any, Literal, Protocol

from opentelemetry import context as otel_context

from askdocs.config import Settings

_logger = logging.getLogger(__name__)
_NOOP_TRACE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "askdocs_noop_trace_id",
    default=None,
)

SpanLevel = Literal["DEBUG", "DEFAULT", "WARNING", "ERROR"]


class SpanHandle(Protocol):
    """Active trace, span, or generation handle returned by a Tracer context manager."""

    @property
    def trace_id(self) -> str:
        """32-character hex trace identifier shared by all observations in this request."""
        ...

    def update(
        self,
        *,
        input: Any = None,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
        usage_details: Mapping[str, int] | None = None,
        cost_details: Mapping[str, float] | None = None,
        model: str | None = None,
        level: SpanLevel | None = None,
        status_message: str | None = None,
    ) -> None:
        """Attach outputs, metadata, token usage, or computed cost to the active observation."""
        ...


class Tracer(Protocol):
    """Observability interface isolating Langfuse from pipeline and test code."""

    def start_trace(
        self,
        name: str,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[SpanHandle]:
        """Start a root request trace and bind it to the current context."""
        ...

    def start_span(
        self,
        name: str,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[SpanHandle]:
        """Start a child span within the active trace context."""
        ...

    def start_generation(
        self,
        name: str,
        *,
        model: str = "",
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[SpanHandle]:
        """Start a child LLM generation observation within the active trace context."""
        ...

    def score_trace(
        self,
        trace_id: str,
        *,
        name: str,
        value: float,
        comment: str | None = None,
    ) -> None:
        """Attach a numeric evaluation score to an existing trace."""
        ...

    def flush(self) -> None:
        """Synchronously export any buffered telemetry events."""
        ...

    def shutdown(self) -> None:
        """Flush pending telemetry and release background resources."""
        ...


class _NoopSpanHandle:
    def __init__(self, trace_id: str) -> None:
        self._trace_id = trace_id

    @property
    def trace_id(self) -> str:
        return self._trace_id

    def update(
        self,
        *,
        input: Any = None,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
        usage_details: Mapping[str, int] | None = None,
        cost_details: Mapping[str, float] | None = None,
        model: str | None = None,
        level: SpanLevel | None = None,
        status_message: str | None = None,
    ) -> None:
        del input, output, metadata, usage_details, cost_details, model, level, status_message


class NoopTracer:
    """Zero-network tracer generating 32-hex trace IDs with ContextVar propagation."""

    @contextmanager
    def start_trace(
        self,
        name: str,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        """Create a local 32-hex trace ID scoped to the current ContextVar context."""
        del name, input, metadata
        trace_id = uuid.uuid4().hex
        token = _NOOP_TRACE_ID.set(trace_id)
        try:
            yield _NoopSpanHandle(trace_id)
        finally:
            _NOOP_TRACE_ID.reset(token)

    @contextmanager
    def start_span(
        self,
        name: str,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        """Yield a handle carrying the active trace ID (or a fresh ID if unattached)."""
        del name, input, metadata
        yield _NoopSpanHandle(_NOOP_TRACE_ID.get() or uuid.uuid4().hex)

    @contextmanager
    def start_generation(
        self,
        name: str,
        *,
        model: str = "",
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        """Yield a handle carrying the active trace ID for an LLM call."""
        del name, model, input, metadata
        yield _NoopSpanHandle(_NOOP_TRACE_ID.get() or uuid.uuid4().hex)

    def score_trace(
        self,
        trace_id: str,
        *,
        name: str,
        value: float,
        comment: str | None = None,
    ) -> None:
        """No-op score attachment."""
        del trace_id, name, value, comment

    def flush(self) -> None:
        """No-op flush."""

    def shutdown(self) -> None:
        """No-op shutdown."""


class _LangfuseObservationProtocol(Protocol):
    trace_id: str

    def update(self, **kwargs: Any) -> Any: ...


class _LangfuseClientProtocol(Protocol):
    def start_as_current_observation(
        self, **kwargs: Any
    ) -> AbstractContextManager[_LangfuseObservationProtocol]: ...

    def create_score(self, **kwargs: Any) -> Any: ...

    def flush(self) -> None: ...

    def shutdown(self) -> None: ...


class _LangfuseSpanHandle:
    def __init__(self, observation: _LangfuseObservationProtocol, fallback_trace_id: str) -> None:
        self._observation = observation
        raw_id = getattr(observation, "trace_id", None)
        self._trace_id = str(raw_id) if raw_id else fallback_trace_id

    @property
    def trace_id(self) -> str:
        return self._trace_id

    def update(
        self,
        *,
        input: Any = None,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
        usage_details: Mapping[str, int] | None = None,
        cost_details: Mapping[str, float] | None = None,
        model: str | None = None,
        level: SpanLevel | None = None,
        status_message: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {}
        if input is not None:
            payload["input"] = input
        if output is not None:
            payload["output"] = output
        if metadata is not None:
            payload["metadata"] = dict(metadata)
        if usage_details is not None:
            payload["usage_details"] = dict(usage_details)
        if cost_details is not None:
            payload["cost_details"] = dict(cost_details)
        if model is not None:
            payload["model"] = model
        if level is not None:
            payload["level"] = level
        if status_message is not None:
            payload["status_message"] = status_message
        if not payload:
            return
        try:
            self._observation.update(**payload)
        except Exception:
            _logger.warning("Failed to update Langfuse observation", exc_info=True)


class LangfuseTracer:
    """OpenTelemetry-backed Langfuse v5 tracer adapter implementing Tracer."""

    def __init__(self, client: _LangfuseClientProtocol) -> None:
        self._client = client

    @classmethod
    def from_settings(cls, settings: Settings) -> LangfuseTracer:
        """Construct a LangfuseTracer configured from runtime Settings."""
        from langfuse import Langfuse

        public_key = settings.langfuse_public_key.strip()
        secret_key = settings.langfuse_secret_key.get_secret_value().strip()
        if not public_key or not secret_key:
            raise ValueError(
                "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY must be set to enable LangfuseTracer"
            )
        client: Any = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=settings.effective_langfuse_host,
            environment=settings.observability.environment,
            sample_rate=settings.observability.sample_rate,
        )
        return cls(client=client)

    @contextmanager
    def _observe(
        self,
        *,
        as_type: Literal["span", "generation"],
        name: str,
        model: str | None = None,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        fallback_trace_id = uuid.uuid4().hex
        kwargs: dict[str, Any] = {
            "as_type": as_type,
            "name": name,
        }
        if input is not None:
            kwargs["input"] = input
        if metadata is not None:
            kwargs["metadata"] = dict(metadata)
        if as_type == "generation" and model:
            kwargs["model"] = model

        try:
            cm = self._client.start_as_current_observation(**kwargs)
            obs = cm.__enter__()
        except Exception:
            _logger.warning("Failed to start Langfuse observation '%s'", name, exc_info=True)
            yield _NoopSpanHandle(fallback_trace_id)
            return

        handle = _LangfuseSpanHandle(obs, fallback_trace_id)
        try:
            yield handle
        except BaseException as exc:
            try:
                obs.update(level="ERROR", status_message=str(exc))
            except Exception:
                _logger.warning("Failed to mark Langfuse observation error", exc_info=True)
            cm.__exit__(type(exc), exc, exc.__traceback__)
            raise
        else:
            cm.__exit__(None, None, None)

    @contextmanager
    def start_trace(
        self,
        name: str,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        """Start a root Langfuse span representing one end-to-end request trace."""
        token = otel_context.attach(otel_context.Context())
        try:
            with self._observe(
                as_type="span", name=name, input=input, metadata=metadata
            ) as span:
                yield span
        finally:
            otel_context.detach(token)

    def start_span(
        self,
        name: str,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[SpanHandle]:
        """Start a child Langfuse span within the active OpenTelemetry context."""
        return self._observe(as_type="span", name=name, input=input, metadata=metadata)

    def start_generation(
        self,
        name: str,
        *,
        model: str = "",
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[SpanHandle]:
        """Start a child Langfuse generation observation for an LLM completion call."""
        return self._observe(
            as_type="generation",
            name=name,
            model=model or None,
            input=input,
            metadata=metadata,
        )

    def score_trace(
        self,
        trace_id: str,
        *,
        name: str,
        value: float,
        comment: str | None = None,
    ) -> None:
        """Attach a numeric evaluation score to a trace in Langfuse."""
        try:
            self._client.create_score(
                trace_id=trace_id,
                name=name,
                value=float(value),
                data_type="NUMERIC",
                comment=comment,
            )
        except Exception:
            _logger.warning("Failed to record Langfuse score '%s'", name, exc_info=True)

    def flush(self) -> None:
        """Flush buffered Langfuse telemetry without raising into request handlers."""
        try:
            self._client.flush()
        except Exception:
            _logger.warning("Failed to flush Langfuse client", exc_info=True)

    def shutdown(self) -> None:
        """Shutdown the Langfuse client cleanly."""
        try:
            self._client.shutdown()
        except Exception:
            _logger.warning("Failed to shut down Langfuse client", exc_info=True)


def build_tracer(settings: Settings) -> Tracer:
    """Return a LangfuseTracer when enabled and configured, else a NoopTracer."""
    if not settings.observability.enabled:
        return NoopTracer()
    has_public = bool(settings.langfuse_public_key.strip())
    has_secret = bool(settings.langfuse_secret_key.get_secret_value().strip())
    if not (has_public and has_secret):
        return NoopTracer()
    return LangfuseTracer.from_settings(settings)
