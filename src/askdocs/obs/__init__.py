"""Tracing, cost accounting, and structured request logging (M4-M5)."""

from askdocs.obs.cost import compute_cost_usd
from askdocs.obs.logging import RequestLogRecord, log_ask_request
from askdocs.obs.tracing import (
    LangfuseTracer,
    NoopTracer,
    SpanHandle,
    Tracer,
    build_tracer,
)

__all__ = [
    "LangfuseTracer",
    "NoopTracer",
    "RequestLogRecord",
    "SpanHandle",
    "Tracer",
    "build_tracer",
    "compute_cost_usd",
    "log_ask_request",
]
