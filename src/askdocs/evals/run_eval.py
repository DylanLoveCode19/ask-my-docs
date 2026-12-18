"""Deterministic and LLM-judged evaluation CLI for `make eval-fast` and `make eval-full` (M2-M6)."""

from __future__ import annotations

import argparse
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from askdocs.config import Settings
from askdocs.evals.metrics import (
    GenerationEvalSummary,
    QuestionGenerationResult,
    RetrievalEvalSummary,
    StageLatencies,
    evaluate_generation_results,
    evaluate_retrieval_results,
    load_golden_dataset,
)
from askdocs.evals.ragas_runner import (
    EvalDiskCache,
    LiveRagasScorer,
    RagasEvalSummary,
    RagasSample,
    RagasScorer,
    run_ragas_eval,
)
from askdocs.evals.report import (
    EvalMetrics,
    EvalReport,
    compute_config_hash,
    evaluate_gate,
    format_report_markdown,
    get_git_sha,
    load_baseline,
    load_thresholds,
    utc_now_iso,
    write_eval_report,
)
from askdocs.generation.citations import GenerationResult, GroundedGenerator
from askdocs.generation.llm import LLMClient, OpenAILLMClient
from askdocs.obs.tracing import NoopTracer, Tracer, build_tracer
from askdocs.retrieval.fusion import RetrievedChunk
from askdocs.retrieval.pipeline import (
    RetrievalMode,
    RetrievalPipeline,
    build_retrieval_pipeline,
)

_MODES: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid", "hybrid+rerank")


def run_fast_eval(
    settings: Settings,
    *,
    pipeline: RetrievalPipeline | None = None,
    top_k: int | None = None,
    modes: Sequence[RetrievalMode] | None = None,
) -> dict[RetrievalMode, RetrievalEvalSummary]:
    """Run deterministic retrieval eval (bm25, dense, hybrid, hybrid+rerank) with zero LLM calls."""
    k = top_k if top_k is not None else settings.retrieval.top_k
    if k <= 0:
        raise ValueError("top_k must be positive")
    active_modes: tuple[RetrievalMode, ...] = tuple(modes) if modes is not None else _MODES
    if not active_modes:
        raise ValueError("modes must not be empty")

    items = load_golden_dataset(Path(settings.eval.golden_path))
    answerable = [item for item in items if item.answerable]

    owned_client = None
    active_pipeline = pipeline
    if active_pipeline is None:
        active_pipeline, owned_client = build_retrieval_pipeline(
            settings,
            enable_reranker="hybrid+rerank" in active_modes,
        )

    try:
        summaries: dict[RetrievalMode, RetrievalEvalSummary] = {}
        for mode in active_modes:
            retrieved_by_id: dict[str, list[str]] = {}
            latencies_ms: dict[str, float] = {}
            stage_latencies_ms: dict[str, StageLatencies] = {}
            for item in answerable:
                result = active_pipeline.retrieve(item.question, mode=mode, top_k=k)
                retrieved_by_id[item.id] = [rc.chunk.doc for rc in result.chunks]
                latencies_ms[item.id] = result.total_ms
                stage_latencies_ms[item.id] = StageLatencies(
                    bm25_ms=result.bm25_ms,
                    dense_ms=result.dense_ms,
                    fuse_ms=result.fuse_ms,
                    rerank_ms=result.rerank_ms,
                    total_ms=result.total_ms,
                )
            summaries[mode] = evaluate_retrieval_results(
                mode=mode,
                items=items,
                retrieved_by_id=retrieved_by_id,
                latencies_ms=latencies_ms,
                k=k,
                stage_latencies_ms=stage_latencies_ms,
            )
        return summaries
    finally:
        if owned_client is not None:
            owned_client.close()


def _ordered_modes(summaries: Mapping[RetrievalMode, RetrievalEvalSummary]) -> list[RetrievalMode]:
    return [mode for mode in _MODES if mode in summaries]


def _format_delta(after: float, before: float, *, unit: str = "", precision: int = 3) -> str:
    diff = after - before
    sign = "+" if diff >= 0 else ""
    suffix = f" {unit}" if unit else ""
    return (
        f"{before:.{precision}f}{suffix} -> {after:.{precision}f}{suffix} "
        f"({sign}{diff:.{precision}f}{suffix})"
    )


def format_retrieval_table(summaries: Mapping[RetrievalMode, RetrievalEvalSummary]) -> str:
    """Format bm25 / dense / hybrid / hybrid+rerank metrics and per-stage latencies as ASCII."""
    sample = next(iter(summaries.values()))
    k = sample.k
    header = (
        f"{'Mode':<13} | {'Hit@1':>6} | {'Hit@3':>6} | {f'Hit@{k}':>6} | "
        f"{f'MRR@{k}':>6} | {'BM25 ms':>7} | {'Dense ms':>8} | {'Fuse ms':>7} | "
        f"{'Rerank ms':>9} | {'Total ms':>8} | {'p50 ms':>7} | {'p95 ms':>7}"
    )
    divider = "-" * len(header)
    lines = [
        f"eval-fast ({sample.num_questions} answerable questions, k={k})",
        header,
        divider,
    ]
    for mode in _ordered_modes(summaries):
        s = summaries[mode]
        st = s.mean_stage_ms
        lines.append(
            f"{mode:<13} | {s.hit_at_1:>6.3f} | {s.hit_at_3:>6.3f} | {s.hit_at_k:>6.3f} | "
            f"{s.mrr:>6.3f} | {st.bm25_ms:>7.1f} | {st.dense_ms:>8.1f} | {st.fuse_ms:>7.2f} | "
            f"{st.rerank_ms:>9.1f} | {s.mean_latency_ms:>8.1f} | "
            f"{s.p50_latency_ms:>7.1f} | {s.p95_latency_ms:>7.1f}"
        )

    if "hybrid" in summaries and "hybrid+rerank" in summaries:
        before = summaries["hybrid"]
        after = summaries["hybrid+rerank"]
        lines.append(divider)
        lines.append("Before/After rerank (hybrid -> hybrid+rerank):")
        lines.append(f"  Hit@1:        {_format_delta(after.hit_at_1, before.hit_at_1)}")
        lines.append(f"  Hit@3:        {_format_delta(after.hit_at_3, before.hit_at_3)}")
        lines.append(f"  Hit@{k}:        {_format_delta(after.hit_at_k, before.hit_at_k)}")
        lines.append(f"  MRR@{k}:        {_format_delta(after.mrr, before.mrr)}")
        mean_delta = _format_delta(
            after.mean_latency_ms, before.mean_latency_ms, unit="ms", precision=1
        )
        p95_delta = _format_delta(
            after.p95_latency_ms, before.p95_latency_ms, unit="ms", precision=1
        )
        lines.append(f"  Mean latency: {mean_delta}")
        lines.append(f"  p95 latency:  {p95_delta}")

    for mode in _ordered_modes(summaries):
        misses = [row.id for row in summaries[mode].per_question if row.hit_at_k == 0.0]
        if misses:
            lines.append(f"  {mode} misses@{k}: {', '.join(misses)}")
    return "\n".join(lines)


def format_retrieval_markdown(summaries: Mapping[RetrievalMode, RetrievalEvalSummary]) -> str:
    """Format retrieval comparison metrics and per-stage latencies as a Markdown table."""
    sample = next(iter(summaries.values()))
    k = sample.k
    lines = [
        (
            f"| Mode | Hit@1 | Hit@3 | Hit@{k} | MRR@{k} | "
            "BM25 ms | Dense ms | Fuse ms | Rerank ms | Total ms | p50 ms | p95 ms |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in _ordered_modes(summaries):
        s = summaries[mode]
        st = s.mean_stage_ms
        lines.append(
            f"| `{mode}` | {s.hit_at_1:.3f} | {s.hit_at_3:.3f} | {s.hit_at_k:.3f} | "
            f"{s.mrr:.3f} | {st.bm25_ms:.1f} | {st.dense_ms:.1f} | {st.fuse_ms:.2f} | "
            f"{st.rerank_ms:.1f} | {s.mean_latency_ms:.1f} | "
            f"{s.p50_latency_ms:.1f} | {s.p95_latency_ms:.1f} |"
        )

    if "hybrid" in summaries and "hybrid+rerank" in summaries:
        before = summaries["hybrid"]
        after = summaries["hybrid+rerank"]
        mean_delta = _format_delta(
            after.mean_latency_ms, before.mean_latency_ms, unit="ms", precision=1
        )
        p95_delta = _format_delta(
            after.p95_latency_ms, before.p95_latency_ms, unit="ms", precision=1
        )
        lines.extend(
            [
                "",
                "**Before/After rerank (`hybrid` -> `hybrid+rerank`):**",
                f"- Hit@1: {_format_delta(after.hit_at_1, before.hit_at_1)}",
                f"- Hit@3: {_format_delta(after.hit_at_3, before.hit_at_3)}",
                f"- Hit@{k}: {_format_delta(after.hit_at_k, before.hit_at_k)}",
                f"- MRR@{k}: {_format_delta(after.mrr, before.mrr)}",
                f"- Mean latency: {mean_delta}",
                f"- p95 latency: {p95_delta}",
            ]
        )
    return "\n".join(lines)


def _serialize_retrieval_modes(
    summaries: Mapping[RetrievalMode, RetrievalEvalSummary],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for mode in _ordered_modes(summaries):
        s = summaries[mode]
        out[mode] = {
            "hit_at_1": round(s.hit_at_1, 4),
            "hit_at_3": round(s.hit_at_3, 4),
            "hit_at_k": round(s.hit_at_k, 4),
            "mrr": round(s.mrr, 4),
            "mean_latency_ms": round(s.mean_latency_ms, 2),
            "p50_latency_ms": round(s.p50_latency_ms, 2),
            "p95_latency_ms": round(s.p95_latency_ms, 2),
            "mean_stage_ms": s.mean_stage_ms.model_dump(),
            "p50_stage_ms": s.p50_stage_ms.model_dump(),
            "p95_stage_ms": s.p95_stage_ms.model_dump(),
        }
    return out


def _generation_cache_key(
    question_id: str,
    question: str,
    chunk_ids: Sequence[str],
    config_hash: str,
) -> str:
    return EvalDiskCache.make_key(
        "gen",
        {
            "id": question_id,
            "question": question,
            "chunk_ids": list(chunk_ids),
            "config_hash": config_hash,
        },
    )


def _run_generation_with_details(
    settings: Settings,
    *,
    pipeline: RetrievalPipeline,
    llm_client: LLMClient,
    tracer: Tracer,
    top_k: int,
    config_hash: str,
    cache: EvalDiskCache | None,
    attach_scores: bool,
) -> tuple[GenerationEvalSummary, list[RagasSample], dict[str, str]]:
    items = load_golden_dataset(Path(settings.eval.golden_path))
    generator = GroundedGenerator(
        llm_client=llm_client,
        config=settings.generation,
        price_input_per_m=settings.llm_price_input_per_m,
        price_output_per_m=settings.llm_price_output_per_m,
        tracer=tracer,
    )

    rows: list[QuestionGenerationResult] = []
    retrieved_by_id: dict[str, list[RetrievedChunk]] = {}
    ragas_samples: list[RagasSample] = []
    trace_id_by_id: dict[str, str] = {}

    for item in items:
        started = time.perf_counter()
        with tracer.start_trace(
            "eval_ask",
            input={"id": item.id, "question": item.question, "top_k": top_k},
            metadata={"eval_mode": "generation", "answerable": item.answerable},
        ) as root_span:
            trace_id = root_span.trace_id
            retrieval = pipeline.retrieve(item.question, mode="hybrid+rerank", top_k=top_k)
            chunk_ids = [rc.chunk.chunk_id for rc in retrieval.chunks]
            cache_key = (
                _generation_cache_key(item.id, item.question, chunk_ids, config_hash)
                if cache is not None
                else ""
            )
            cached_gen = cache.get(cache_key) if (cache is not None and cache_key) else None
            if cached_gen is not None:
                generation = GenerationResult.model_validate(cached_gen)
                elapsed_ms = retrieval.total_ms + generation.generate_ms + generation.validate_ms
            else:
                generation = generator.generate(item.question, retrieval.chunks)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                if cache is not None and cache_key:
                    cache.put(cache_key, generation.model_dump())

            root_span.update(
                output={
                    "refused": generation.refused,
                    "refusal_reason": generation.refusal_reason,
                    "citation_count": len(generation.citations),
                },
                metadata={
                    "latency_ms": round(elapsed_ms, 3),
                    "cost_usd": generation.usage.cost_usd,
                },
            )

        trace_id_by_id[item.id] = trace_id
        retrieved_by_id[item.id] = list(retrieval.chunks)
        rows.append(
            QuestionGenerationResult(
                id=item.id,
                answerable=item.answerable,
                refused=generation.refused,
                refusal_reason=generation.refusal_reason,
                attempts=generation.attempts,
                citations=generation.citations,
                citations_valid=True,
                latency_ms=elapsed_ms,
                stage_latencies=StageLatencies(
                    bm25_ms=retrieval.bm25_ms,
                    dense_ms=retrieval.dense_ms,
                    fuse_ms=retrieval.fuse_ms,
                    rerank_ms=retrieval.rerank_ms,
                    generate_ms=generation.generate_ms,
                    validate_ms=generation.validate_ms,
                    total_ms=elapsed_ms,
                ),
                trace_id=trace_id,
                usage=generation.usage,
            )
        )
        if item.answerable and not generation.refused:
            ragas_samples.append(
                RagasSample(
                    id=item.id,
                    question=item.question,
                    answer=generation.answer,
                    contexts=[
                        (
                            f"[doc: {rc.chunk.doc} | "
                            f"section: {rc.chunk.heading_path or '(root)'}]\n{rc.chunk.text}"
                        )
                        for rc in retrieval.chunks
                    ],
                    reference_answer=item.reference_answer,
                )
            )

    summary = evaluate_generation_results(
        rows,
        retrieved_by_id=retrieved_by_id,
        config=settings.generation,
    )
    if attach_scores:
        for row in summary.per_question:
            if not row.trace_id:
                continue
            tracer.score_trace(
                row.trace_id,
                name="citation_valid",
                value=1.0 if row.citations_valid else 0.0,
            )
            if not row.answerable:
                tracer.score_trace(
                    row.trace_id,
                    name="refusal_correct",
                    value=1.0 if row.refused else 0.0,
                )
        tracer.flush()

    return summary, ragas_samples, trace_id_by_id


def run_generation_eval(
    settings: Settings,
    *,
    pipeline: RetrievalPipeline | None = None,
    llm_client: LLMClient | None = None,
    tracer: Tracer | None = None,
    enable_tracing: bool = False,
    top_k: int | None = None,
    use_cache: bool = False,
) -> GenerationEvalSummary:
    """Run grounded generation + citation enforcement across all golden questions."""
    k = top_k if top_k is not None else settings.retrieval.top_k
    if k <= 0:
        raise ValueError("top_k must be positive")

    owned_tracer: Tracer | None = None
    active_tracer: Tracer = tracer or NoopTracer()
    if tracer is None and enable_tracing:
        owned_tracer = build_tracer(settings)
        active_tracer = owned_tracer

    owned_client = None
    active_pipeline = pipeline
    if active_pipeline is None:
        active_pipeline, owned_client = build_retrieval_pipeline(
            settings,
            enable_reranker=True,
            tracer=active_tracer,
        )

    active_llm = llm_client or OpenAILLMClient.from_settings(settings)
    cache = EvalDiskCache(Path(settings.eval.cache_dir)) if use_cache else None
    config_hash = compute_config_hash(settings, top_k=k)

    try:
        summary, _, _ = _run_generation_with_details(
            settings,
            pipeline=active_pipeline,
            llm_client=active_llm,
            tracer=active_tracer,
            top_k=k,
            config_hash=config_hash,
            cache=cache,
            attach_scores=enable_tracing or tracer is not None,
        )
        return summary
    finally:
        if owned_tracer is not None:
            owned_tracer.shutdown()
        if owned_client is not None:
            owned_client.close()


def build_fast_eval_report(
    settings: Settings,
    summaries: Mapping[RetrievalMode, RetrievalEvalSummary],
    *,
    top_k: int,
    thresholds_path: Path | None = None,
    baseline_path: Path | None = None,
) -> EvalReport:
    """Assemble a gated EvalReport from deterministic eval-fast retrieval summaries."""
    items = load_golden_dataset(Path(settings.eval.golden_path))
    num_answerable = sum(1 for item in items if item.answerable)
    num_unanswerable = len(items) - num_answerable
    primary = summaries.get("hybrid+rerank") or next(iter(summaries.values()))

    metrics = EvalMetrics(
        hit_at_1=primary.hit_at_1,
        hit_at_3=primary.hit_at_3,
        hit_at_5=primary.hit_at_k,
        mrr=primary.mrr,
        retrieval_latency_p50_s=primary.p50_latency_ms / 1000.0,
        retrieval_latency_p95_s=primary.p95_latency_ms / 1000.0,
        latency_p50_s=primary.p50_latency_ms / 1000.0,
        latency_p95_s=primary.p95_latency_ms / 1000.0,
        cost_per_request_usd=0.0,
        total_cost_usd=0.0,
    )
    t_path = thresholds_path or Path(settings.eval.thresholds_path)
    b_path = baseline_path or Path(settings.eval.baseline_path)
    thresholds = load_thresholds(t_path)
    baseline = load_baseline(b_path)
    gate = evaluate_gate(
        metrics,
        mode="fast",
        thresholds=thresholds,
        baseline=baseline,
        baseline_path=str(b_path) if baseline is not None else None,
    )
    return EvalReport(
        mode="fast",
        git_sha=get_git_sha(),
        timestamp_utc=utc_now_iso(),
        config_hash=compute_config_hash(settings, top_k=top_k),
        k=top_k,
        num_answerable=num_answerable,
        num_unanswerable=num_unanswerable,
        metrics=metrics,
        retrieval_modes=_serialize_retrieval_modes(summaries),
        gate=gate,
    )


def run_full_eval(
    settings: Settings,
    *,
    pipeline: RetrievalPipeline | None = None,
    llm_client: LLMClient | None = None,
    ragas_scorer: RagasScorer | None = None,
    tracer: Tracer | None = None,
    enable_tracing: bool = False,
    top_k: int | None = None,
    max_samples: int | None = None,
    use_cache: bool = True,
    thresholds_path: Path | None = None,
    baseline_path: Path | None = None,
) -> EvalReport:
    """Run full retrieval + grounded generation + cached Ragas eval and evaluate CI gate."""
    k = top_k if top_k is not None else settings.retrieval.top_k
    if k <= 0:
        raise ValueError("top_k must be positive")
    effective_max = max_samples if max_samples is not None else settings.eval.ragas_max_samples
    if effective_max <= 0:
        raise ValueError("max_samples must be positive")

    owned_tracer: Tracer | None = None
    active_tracer: Tracer = tracer or NoopTracer()
    if tracer is None and enable_tracing:
        owned_tracer = build_tracer(settings)
        active_tracer = owned_tracer

    owned_client = None
    active_pipeline = pipeline
    if active_pipeline is None:
        active_pipeline, owned_client = build_retrieval_pipeline(
            settings,
            enable_reranker=True,
            tracer=active_tracer,
        )

    active_llm = llm_client or OpenAILLMClient.from_settings(settings)
    active_scorer = ragas_scorer or LiveRagasScorer.from_settings(settings)
    cache = EvalDiskCache(Path(settings.eval.cache_dir)) if use_cache else None
    config_hash = compute_config_hash(settings, top_k=k)

    try:
        retrieval_summaries = run_fast_eval(settings, pipeline=active_pipeline, top_k=k)
        gen_summary, ragas_samples, trace_id_by_id = _run_generation_with_details(
            settings,
            pipeline=active_pipeline,
            llm_client=active_llm,
            tracer=active_tracer,
            top_k=k,
            config_hash=config_hash,
            cache=cache,
            attach_scores=enable_tracing or tracer is not None,
        )
        ragas_summary: RagasEvalSummary = run_ragas_eval(
            ragas_samples,
            scorer=active_scorer,
            cache=cache,
            config_hash=config_hash,
            max_samples=effective_max,
        )

        if enable_tracing or tracer is not None:
            for sample_score in ragas_summary.per_sample:
                trace_id = trace_id_by_id.get(sample_score.id, "")
                if not trace_id:
                    continue
                active_tracer.score_trace(
                    trace_id, name="faithfulness", value=sample_score.faithfulness
                )
                active_tracer.score_trace(
                    trace_id, name="answer_relevancy", value=sample_score.answer_relevancy
                )
                active_tracer.score_trace(
                    trace_id, name="context_precision", value=sample_score.context_precision
                )
            active_tracer.flush()

        primary = retrieval_summaries["hybrid+rerank"]
        metrics = EvalMetrics(
            hit_at_1=primary.hit_at_1,
            hit_at_3=primary.hit_at_3,
            hit_at_5=primary.hit_at_k,
            mrr=primary.mrr,
            retrieval_latency_p50_s=primary.p50_latency_ms / 1000.0,
            retrieval_latency_p95_s=primary.p95_latency_ms / 1000.0,
            citation_validity_rate=gen_summary.citation_validity_rate,
            refusal_accuracy=gen_summary.refusal_accuracy,
            answerable_answered_rate=gen_summary.answerable_answered_rate,
            false_refusal_rate=gen_summary.false_refusal_rate,
            faithfulness=ragas_summary.faithfulness,
            answer_relevancy=ragas_summary.answer_relevancy,
            context_precision=ragas_summary.context_precision,
            ragas_num_samples=ragas_summary.num_samples,
            latency_p50_s=gen_summary.p50_latency_ms / 1000.0,
            latency_p95_s=gen_summary.p95_latency_ms / 1000.0,
            cost_per_request_usd=gen_summary.mean_cost_usd,
            total_cost_usd=gen_summary.total_cost_usd,
        )
        t_path = thresholds_path or Path(settings.eval.thresholds_path)
        b_path = baseline_path or Path(settings.eval.baseline_path)
        thresholds = load_thresholds(t_path)
        baseline = load_baseline(b_path)
        gate = evaluate_gate(
            metrics,
            mode="full",
            thresholds=thresholds,
            baseline=baseline,
            baseline_path=str(b_path) if baseline is not None else None,
        )
        return EvalReport(
            mode="full",
            git_sha=get_git_sha(),
            timestamp_utc=utc_now_iso(),
            config_hash=config_hash,
            k=k,
            num_answerable=gen_summary.num_answerable,
            num_unanswerable=gen_summary.num_unanswerable,
            metrics=metrics,
            retrieval_modes=_serialize_retrieval_modes(retrieval_summaries),
            generation_summary=gen_summary.model_dump(exclude={"per_question"}),
            ragas_summary=ragas_summary.model_dump(exclude={"per_sample"}),
            gate=gate,
        )
    finally:
        if owned_tracer is not None:
            owned_tracer.shutdown()
        if owned_client is not None:
            owned_client.close()


def format_generation_summary(summary: GenerationEvalSummary) -> str:
    """Format M4/M5 generation, citation validity, refusal accuracy, latency, and cost summary."""
    total_q = summary.num_answerable + summary.num_unanswerable
    p50_st = summary.p50_stage_ms
    p95_st = summary.p95_stage_ms
    lines = [
        f"eval-generation ({total_q} questions: {summary.num_answerable} answerable, "
        f"{summary.num_unanswerable} unanswerable)",
        f"  Citation validity rate:   {summary.citation_validity_rate:.3f} "
        f"({summary.answered_count} non-refused answers)",
        f"  Refusal accuracy:         {summary.refusal_accuracy:.3f} "
        f"(unanswerable refused)",
        f"  Answerable answered rate: {summary.answerable_answered_rate:.3f} "
        f"(false refusal rate: {summary.false_refusal_rate:.3f})",
        f"  Corrective retries used:  {summary.retry_count}",
        f"  Refusals by reason:       {summary.refusals_by_reason}",
        f"  Latency mean / p50 / p95: {summary.mean_latency_ms:.1f} ms / "
        f"{summary.p50_latency_ms:.1f} ms / {summary.p95_latency_ms:.1f} ms",
        f"  Stage p50 / p95 (ms):     "
        f"bm25 {p50_st.bm25_ms:.1f}/{p95_st.bm25_ms:.1f}, "
        f"dense {p50_st.dense_ms:.1f}/{p95_st.dense_ms:.1f}, "
        f"fuse {p50_st.fuse_ms:.2f}/{p95_st.fuse_ms:.2f}, "
        f"rerank {p50_st.rerank_ms:.1f}/{p95_st.rerank_ms:.1f}, "
        f"generate {p50_st.generate_ms:.1f}/{p95_st.generate_ms:.1f}, "
        f"validate {p50_st.validate_ms:.2f}/{p95_st.validate_ms:.2f}",
        f"  Tokens (in / out):        {summary.total_prompt_tokens} / "
        f"{summary.total_completion_tokens}",
        f"  Cost total/mean/p50/p95:  ${summary.total_cost_usd:.5f} / "
        f"${summary.mean_cost_usd:.5f} / ${summary.p50_cost_usd:.5f} / ${summary.p95_cost_usd:.5f}",
    ]
    false_refusals = [r.id for r in summary.per_question if r.answerable and r.refused]
    missed_refusals = [r.id for r in summary.per_question if not r.answerable and not r.refused]
    invalid_cites = [r.id for r in summary.per_question if not r.citations_valid]
    if false_refusals:
        lines.append(f"  False refusals (answerable): {', '.join(false_refusals)}")
    if missed_refusals:
        lines.append(f"  Missed refusals (unanswerable): {', '.join(missed_refusals)}")
    if invalid_cites:
        lines.append(f"  Invalid citations: {', '.join(invalid_cites)}")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m askdocs.evals.run_eval",
        description="Run Ask My Docs evaluation suite and CI regression gate.",
    )
    parser.add_argument(
        "--mode",
        choices=("fast", "generation", "full"),
        default="fast",
        help=(
            "Evaluation mode: 'fast' (deterministic retrieval + CI gate, no LLM), "
            "'generation' (citation & refusal eval), or 'full' (Ragas + CI gate)."
        ),
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Override retrieval top-k for hit@k and MRR@k.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap number of samples sent to the Ragas judge in --mode full.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Output the retrieval comparison table as GitHub-Flavored Markdown.",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Send Langfuse traces and attach eval scores during --mode generation or --mode full.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable disk cache for generation and Ragas judge calls.",
    )
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="Write the resulting EvalReport JSON to baseline_path (reports/baseline.json).",
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        default=None,
        help="Override path to thresholds.yaml.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Override path to baseline.json.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Override output directory for reports/eval_<sha>.json and .md.",
    )
    return parser.parse_args(argv)


def _persist_report(
    report: EvalReport,
    settings: Settings,
    *,
    reports_dir: Path | None,
    baseline_path: Path | None,
    write_baseline: bool,
) -> tuple[Path, Path]:
    out_dir = reports_dir or Path(settings.eval.reports_dir)
    json_path, md_path = write_eval_report(report, out_dir)
    if write_baseline:
        b_path = baseline_path or Path(settings.eval.baseline_path)
        b_path.parent.mkdir(parents=True, exist_ok=True)
        b_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return json_path, md_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `make eval-fast`, `--mode generation`, and `make eval-full`."""
    args = _parse_args(argv)
    settings = Settings()
    effective_k = args.k if args.k is not None else settings.retrieval.top_k

    if args.mode == "generation":
        gen_summary = run_generation_eval(
            settings,
            top_k=effective_k,
            enable_tracing=bool(args.trace),
            use_cache=not bool(args.no_cache),
        )
        print(format_generation_summary(gen_summary))
        return 0

    if args.mode == "full":
        report = run_full_eval(
            settings,
            top_k=effective_k,
            max_samples=args.max_samples,
            enable_tracing=bool(args.trace),
            use_cache=not bool(args.no_cache),
            thresholds_path=args.thresholds,
            baseline_path=args.baseline,
        )
        json_path, md_path = _persist_report(
            report,
            settings,
            reports_dir=args.reports_dir,
            baseline_path=args.baseline,
            write_baseline=bool(args.write_baseline),
        )
        print(format_report_markdown(report))
        print(f"Report written to {json_path} and {md_path}")
        return 0 if (report.gate is None or report.gate.passed) else 1

    summaries = run_fast_eval(settings, top_k=effective_k)
    if args.markdown:
        print(format_retrieval_markdown(summaries))
    else:
        print(format_retrieval_table(summaries))

    report = build_fast_eval_report(
        settings,
        summaries,
        top_k=effective_k,
        thresholds_path=args.thresholds,
        baseline_path=args.baseline,
    )
    json_path, md_path = _persist_report(
        report,
        settings,
        reports_dir=args.reports_dir,
        baseline_path=args.baseline,
        write_baseline=bool(args.write_baseline),
    )
    print()
    print(format_report_markdown(report))
    print(f"Report written to {json_path} and {md_path}")
    return 0 if (report.gate is None or report.gate.passed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
