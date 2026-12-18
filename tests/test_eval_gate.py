"""Offline unit tests for M6 evaluation reports, CI gating, and disk-cached Ragas runner."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from shutil import copyfile

import pytest

from askdocs.config import RetrievalConfig, Settings
from askdocs.evals.ragas_runner import (
    EvalDiskCache,
    RagasSample,
    RagasSampleScore,
    run_ragas_eval,
)
from askdocs.evals.report import (
    EvalMetrics,
    EvalReport,
    compute_config_hash,
    evaluate_gate,
    format_report_markdown,
    load_baseline,
    load_thresholds,
    write_eval_report,
)
from askdocs.evals.run_eval import main, run_full_eval
from askdocs.generation.llm import LLMMessage, LLMResponse
from askdocs.ingest.chunking import Chunk
from askdocs.retrieval.fusion import RetrievedChunk
from askdocs.retrieval.pipeline import RetrievalPipeline

ROOT = Path(__file__).resolve().parents[1]


class _FakeRagasScorer:
    def __init__(self, *, score: float = 0.90) -> None:
        self._score = score
        self.calls: list[str] = []

    def score_sample(self, sample: RagasSample) -> RagasSampleScore:
        self.calls.append(sample.id)
        return RagasSampleScore(
            id=sample.id,
            faithfulness=self._score,
            answer_relevancy=self._score - 0.02,
            context_precision=self._score - 0.05,
            cached=False,
        )


def _baseline_report(metrics: EvalMetrics) -> EvalReport:
    return EvalReport(
        mode="full",
        git_sha="base123",
        timestamp_utc="2026-12-18T00:00:00Z",
        config_hash="0" * 16,
        k=5,
        num_answerable=30,
        num_unanswerable=10,
        metrics=metrics,
        retrieval_modes={},
    )


def test_load_real_thresholds_yaml() -> None:
    thresholds = load_thresholds(ROOT / "config/thresholds.yaml")
    assert thresholds.retrieval.hit_at_5_min == pytest.approx(0.80)
    assert thresholds.retrieval.mrr_min == pytest.approx(0.60)
    assert thresholds.citations.validity_min == pytest.approx(1.00)
    assert thresholds.refusal.accuracy_min == pytest.approx(0.80)
    assert thresholds.ragas.faithfulness_min == pytest.approx(0.85)
    assert thresholds.ragas.answer_relevancy_min == pytest.approx(0.80)
    assert thresholds.ragas.context_precision_min == pytest.approx(0.70)
    assert thresholds.performance.latency_p50_max_s == pytest.approx(5.0)
    assert thresholds.performance.latency_p95_max_s == pytest.approx(10.0)
    assert thresholds.performance.cost_per_request_max_usd == pytest.approx(0.005)
    assert thresholds.regression.max_metric_drop_vs_baseline == pytest.approx(0.03)


def test_evaluate_gate_fast_mode_passes_and_catches_k1_regression() -> None:
    thresholds = load_thresholds(ROOT / "config/thresholds.yaml")
    baseline = _baseline_report(
        EvalMetrics(
            hit_at_1=0.867,
            hit_at_3=1.000,
            hit_at_5=1.000,
            mrr=0.922,
            retrieval_latency_p50_s=2.1,
            retrieval_latency_p95_s=2.6,
            latency_p50_s=2.1,
            latency_p95_s=2.6,
            cost_per_request_usd=0.0,
            total_cost_usd=0.0,
        )
    )

    good = EvalMetrics(
        hit_at_1=0.867,
        hit_at_3=1.000,
        hit_at_5=1.000,
        mrr=0.922,
        retrieval_latency_p50_s=2.15,
        retrieval_latency_p95_s=2.70,
        latency_p50_s=2.15,
        latency_p95_s=2.70,
        cost_per_request_usd=0.0,
        total_cost_usd=0.0,
    )
    ok_gate = evaluate_gate(good, mode="fast", thresholds=thresholds, baseline=baseline)
    assert ok_gate.passed is True
    assert ok_gate.failures == []

    # Deliberately broken k=1: still >= 0.80 absolute min, but drops -0.133 vs baseline (> 0.03).
    broken_k1 = good.model_copy(update={"hit_at_5": 0.867, "mrr": 0.867})
    bad_gate = evaluate_gate(broken_k1, mode="fast", thresholds=thresholds, baseline=baseline)
    assert bad_gate.passed is False
    assert any("hit_at_5" in msg for msg in bad_gate.failures)
    assert any("mrr" in msg for msg in bad_gate.failures)


def test_evaluate_gate_full_mode_checks_citations_refusal_ragas_latency_and_cost() -> None:
    thresholds = load_thresholds(ROOT / "config/thresholds.yaml")
    failing_metrics = EvalMetrics(
        hit_at_1=0.70,
        hit_at_3=0.75,
        hit_at_5=0.75,
        mrr=0.55,
        retrieval_latency_p50_s=1.5,
        retrieval_latency_p95_s=2.5,
        citation_validity_rate=0.95,
        refusal_accuracy=0.70,
        answerable_answered_rate=0.90,
        false_refusal_rate=0.10,
        faithfulness=0.80,
        answer_relevancy=0.75,
        context_precision=0.65,
        ragas_num_samples=20,
        latency_p50_s=6.5,
        latency_p95_s=12.5,
        cost_per_request_usd=0.01,
        total_cost_usd=0.40,
    )
    gate = evaluate_gate(failing_metrics, mode="full", thresholds=thresholds, baseline=None)
    assert gate.passed is False
    failed_metrics = {check.metric for check in gate.checks if not check.passed}
    assert {
        "hit_at_5",
        "mrr",
        "citation_validity_rate",
        "refusal_accuracy",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "latency_p50_s",
        "latency_p95_s",
        "cost_per_request_usd",
    }.issubset(failed_metrics)


def test_write_eval_report_and_load_baseline_roundtrip(tmp_path: Path) -> None:
    thresholds = load_thresholds(ROOT / "config/thresholds.yaml")
    metrics = EvalMetrics(
        hit_at_1=0.9,
        hit_at_3=1.0,
        hit_at_5=1.0,
        mrr=0.95,
        retrieval_latency_p50_s=1.2,
        retrieval_latency_p95_s=2.0,
        latency_p50_s=1.2,
        latency_p95_s=2.0,
        cost_per_request_usd=0.0,
        total_cost_usd=0.0,
    )
    gate = evaluate_gate(metrics, mode="fast", thresholds=thresholds, baseline=None)
    report = EvalReport(
        mode="fast",
        git_sha="abc1234",
        timestamp_utc="2026-12-18T12:00:00Z",
        config_hash="f" * 16,
        k=5,
        num_answerable=30,
        num_unanswerable=10,
        metrics=metrics,
        retrieval_modes={},
        gate=gate,
    )

    json_path, md_path = write_eval_report(report, tmp_path)
    assert json_path == tmp_path / "eval_abc1234.json"
    assert md_path == tmp_path / "eval_abc1234.md"
    assert json_path.exists()
    assert md_path.exists()

    reloaded = load_baseline(json_path)
    assert reloaded is not None
    assert reloaded.git_sha == "abc1234"
    assert reloaded.metrics.hit_at_5 == pytest.approx(1.0)

    markdown = format_report_markdown(report)
    assert "eval-fast" in markdown
    assert "| Metric |" in markdown
    assert "PASS" in markdown


def test_ragas_runner_respects_max_samples_and_disk_cache(tmp_path: Path) -> None:
    cache = EvalDiskCache(tmp_path / "cache")
    scorer = _FakeRagasScorer(score=0.92)
    samples = [
        RagasSample(
            id=f"q{i:02d}",
            question=f"Question {i}",
            answer=f"Answer {i}",
            contexts=[f"Context {i}"],
            reference_answer=f"Ref {i}",
        )
        for i in range(1, 6)
    ]

    first = run_ragas_eval(
        samples,
        scorer=scorer,
        cache=cache,
        config_hash="cfg_v1",
        max_samples=3,
    )
    assert first.num_samples == 3
    assert first.cache_misses == 3
    assert first.cache_hits == 0
    assert scorer.calls == ["q01", "q02", "q03"]
    assert first.faithfulness == pytest.approx(0.92)
    assert first.answer_relevancy == pytest.approx(0.90)
    assert first.context_precision == pytest.approx(0.87)

    # Re-run with same config_hash -> 100% cache hit, zero new judge calls.
    second = run_ragas_eval(
        samples,
        scorer=scorer,
        cache=cache,
        config_hash="cfg_v1",
        max_samples=3,
    )
    assert second.cache_hits == 3
    assert second.cache_misses == 0
    assert scorer.calls == ["q01", "q02", "q03"]

    # Changing config_hash invalidates cache cleanly.
    third = run_ragas_eval(
        samples,
        scorer=scorer,
        cache=cache,
        config_hash="cfg_v2",
        max_samples=2,
    )
    assert third.num_samples == 2
    assert third.cache_misses == 2
    assert len(scorer.calls) == 5


def test_run_full_eval_offline_and_gate_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in list(os.environ):
        if name.lower().split("__", maxsplit=1)[0] in Settings.model_fields:
            monkeypatch.delenv(name)
    (tmp_path / "config").mkdir()
    copyfile(ROOT / "config/app.yaml", tmp_path / "config/app.yaml")
    copyfile(ROOT / "config/thresholds.yaml", tmp_path / "config/thresholds.yaml")

    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "q1",
                        "question": "What is the default cache TTL?",
                        "answerable": True,
                        "gold_docs": ["langfuse/caching.mdx"],
                        "reference_answer": "The default cache TTL is 60 seconds.",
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
    monkeypatch.setenv("EVAL__CACHE_DIR", str(tmp_path / "eval_cache"))
    monkeypatch.setenv("EVAL__REPORTS_DIR", str(tmp_path / "reports"))
    settings = Settings()
    assert len(compute_config_hash(settings, top_k=5)) == 16

    chunk = Chunk(
        chunk_id="c_ttl_01",
        doc="langfuse/caching.mdx",
        source="langfuse",
        heading_path="Caching",
        text="The default prompt cache TTL is 60 seconds in Langfuse SDKs.",
        start_char=0,
        end_char=59,
        token_count=11,
    )
    retrieved = [RetrievedChunk(chunk=chunk, score=1.0, source_stage="bm25")]

    class _StubRetriever:
        def retrieve(self, query: str, top_n: int) -> list[RetrievedChunk]:
            del query
            return retrieved[:top_n]

    class _StubReranker:
        def rerank(
            self,
            query: str,
            candidates: Sequence[RetrievedChunk],
            *,
            top_k: int | None = None,
        ) -> list[RetrievedChunk]:
            score = 6.0 if "TTL" in query else -1.5
            out = [
                RetrievedChunk(chunk=c.chunk, score=score, source_stage="rerank")
                for c in candidates
            ]
            return out if top_k is None else out[:top_k]

    llm_calls = 0

    class _StubLLM:
        def complete(
            self,
            messages: Sequence[LLMMessage],
            *,
            temperature: float,
            max_tokens: int,
            json_mode: bool = True,
        ) -> LLMResponse:
            nonlocal llm_calls
            del messages, temperature, max_tokens, json_mode
            llm_calls += 1
            return LLMResponse(
                content=json.dumps(
                    {
                        "answer": "The default cache TTL is 60 seconds.",
                        "refused": False,
                        "citations": [
                            {
                                "chunk_id": "c_ttl_01",
                                "quote": (
                                    "The default prompt cache TTL is 60 seconds in Langfuse SDKs."
                                ),
                            }
                        ],
                    }
                ),
                prompt_tokens=100,
                completion_tokens=30,
                model="fake-llm",
            )

    pipeline = RetrievalPipeline(
        bm25_retriever=_StubRetriever(),
        dense_retriever=_StubRetriever(),
        config=RetrievalConfig(bm25_top_n=5, dense_top_n=5, fusion_top_m=5, top_k=5, rrf_k=60),
        reranker=_StubReranker(),
    )
    scorer = _FakeRagasScorer(score=0.95)

    report = run_full_eval(
        settings,
        pipeline=pipeline,
        llm_client=_StubLLM(),
        ragas_scorer=scorer,
        use_cache=True,
    )
    assert report.mode == "full"
    assert report.gate is not None
    assert report.gate.passed is True
    assert report.metrics.hit_at_5 == pytest.approx(1.0)
    assert report.metrics.citation_validity_rate == pytest.approx(1.0)
    assert report.metrics.refusal_accuracy == pytest.approx(1.0)
    assert report.metrics.faithfulness == pytest.approx(0.95)
    assert llm_calls == 1
    assert len(scorer.calls) == 1

    # Second run reuses both generation cache and Ragas cache -> 0 new LLM/judge calls.
    report_cached = run_full_eval(
        settings,
        pipeline=pipeline,
        llm_client=_StubLLM(),
        ragas_scorer=scorer,
        use_cache=True,
    )
    assert report_cached.gate is not None and report_cached.gate.passed is True
    assert llm_calls == 1
    assert len(scorer.calls) == 1


def test_cli_main_fast_mode_exit_codes_and_write_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from askdocs.evals import run_eval as run_eval_mod
    from askdocs.evals.metrics import RetrievalEvalSummary

    for name in list(os.environ):
        if name.lower().split("__", maxsplit=1)[0] in Settings.model_fields:
            monkeypatch.delenv(name)
    (tmp_path / "config").mkdir()
    copyfile(ROOT / "config/app.yaml", tmp_path / "config/app.yaml")
    copyfile(ROOT / "config/thresholds.yaml", tmp_path / "config/thresholds.yaml")
    copyfile(ROOT / "data/eval/golden.jsonl", tmp_path / "golden.jsonl")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVAL__GOLDEN_PATH", str(tmp_path / "golden.jsonl"))

    def _make_summary(hit_at_k: float, mrr: float) -> dict[str, RetrievalEvalSummary]:
        return {
            "hybrid+rerank": RetrievalEvalSummary(
                mode="hybrid+rerank",
                k=5,
                num_questions=30,
                hit_at_1=hit_at_k,
                hit_at_3=hit_at_k,
                hit_at_k=hit_at_k,
                mrr=mrr,
                mean_latency_ms=1000.0,
                p50_latency_ms=1000.0,
                p95_latency_ms=2000.0,
                per_question=[],
            )
        }

    reports_dir = tmp_path / "out_reports"
    baseline_path = tmp_path / "baseline.json"
    monkeypatch.setattr(run_eval_mod, "run_fast_eval", lambda *a, **kw: _make_summary(1.0, 0.92))

    rc_pass = main(
        [
            "--mode",
            "fast",
            "--reports-dir",
            str(reports_dir),
            "--baseline",
            str(baseline_path),
            "--write-baseline",
        ]
    )
    assert rc_pass == 0
    assert baseline_path.exists()
    assert list(reports_dir.glob("eval_*.json"))
    assert list(reports_dir.glob("eval_*.md"))

    # Simulate regression drop > 0.03 vs written baseline -> CLI must exit 1.
    monkeypatch.setattr(run_eval_mod, "run_fast_eval", lambda *a, **kw: _make_summary(0.86, 0.86))
    rc_fail = main(
        [
            "--mode",
            "fast",
            "--reports-dir",
            str(reports_dir),
            "--baseline",
            str(baseline_path),
        ]
    )
    assert rc_fail == 1
