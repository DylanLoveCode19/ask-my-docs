"""Evaluation report schema, threshold/baseline regression gate, and Markdown summary (M6)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from askdocs.config import Settings

EvalMode = Literal["fast", "generation", "full"]


class RetrievalThresholds(BaseModel):
    """Minimum acceptable retrieval quality thresholds."""

    model_config = ConfigDict(extra="forbid")
    hit_at_5_min: float = Field(ge=0.0, le=1.0)
    mrr_min: float = Field(ge=0.0, le=1.0)


class CitationThresholds(BaseModel):
    """Minimum acceptable citation validity threshold."""

    model_config = ConfigDict(extra="forbid")
    validity_min: float = Field(ge=0.0, le=1.0)


class RefusalThresholds(BaseModel):
    """Minimum acceptable refusal accuracy on unanswerable questions."""

    model_config = ConfigDict(extra="forbid")
    accuracy_min: float = Field(ge=0.0, le=1.0)


class RagasThresholds(BaseModel):
    """Minimum acceptable Ragas LLM-judged metric thresholds."""

    model_config = ConfigDict(extra="forbid")
    faithfulness_min: float = Field(ge=0.0, le=1.0)
    answer_relevancy_min: float = Field(ge=0.0, le=1.0)
    context_precision_min: float = Field(ge=0.0, le=1.0)


class PerformanceThresholds(BaseModel):
    """Maximum acceptable latency and cost thresholds."""

    model_config = ConfigDict(extra="forbid")
    latency_p50_max_s: float = Field(gt=0.0)
    latency_p95_max_s: float = Field(gt=0.0)
    cost_per_request_max_usd: float = Field(ge=0.0)


class RegressionThresholds(BaseModel):
    """Maximum allowed quality metric drop relative to reports/baseline.json."""

    model_config = ConfigDict(extra="forbid")
    max_metric_drop_vs_baseline: float = Field(ge=0.0, le=1.0)


class ThresholdsConfig(BaseModel):
    """Validated schema matching human-owned config/thresholds.yaml."""

    model_config = ConfigDict(extra="forbid")
    retrieval: RetrievalThresholds
    citations: CitationThresholds
    refusal: RefusalThresholds
    ragas: RagasThresholds
    performance: PerformanceThresholds
    regression: RegressionThresholds


class EvalMetrics(BaseModel):
    """Canonical scalar metrics gated against thresholds.yaml and reports/baseline.json."""

    model_config = ConfigDict(frozen=True)

    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr: float
    retrieval_latency_p50_s: float
    retrieval_latency_p95_s: float
    citation_validity_rate: float | None = None
    refusal_accuracy: float | None = None
    answerable_answered_rate: float | None = None
    false_refusal_rate: float | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    ragas_num_samples: int = 0
    latency_p50_s: float
    latency_p95_s: float
    cost_per_request_usd: float = 0.0
    total_cost_usd: float = 0.0


class GateCheck(BaseModel):
    """Outcome of one threshold and/or baseline regression check."""

    model_config = ConfigDict(frozen=True)

    metric: str
    actual: float
    threshold: str
    baseline: float | None = None
    delta: float | None = None
    passed: bool
    reason: str = ""


class GateResult(BaseModel):
    """Aggregated CI gate verdict across all active checks."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    baseline_path: str | None = None
    checks: list[GateCheck]
    failures: list[str]


class EvalReport(BaseModel):
    """Persisted JSON report written to reports/eval_<sha>.json and reports/baseline.json."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    mode: EvalMode
    git_sha: str
    timestamp_utc: str
    config_hash: str
    k: int
    num_answerable: int
    num_unanswerable: int
    metrics: EvalMetrics
    retrieval_modes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    generation_summary: dict[str, Any] | None = None
    ragas_summary: dict[str, Any] | None = None
    gate: GateResult | None = None


def load_thresholds(path: Path) -> ThresholdsConfig:
    """Load and validate CI quality/performance thresholds from YAML."""
    if not path.exists():
        raise FileNotFoundError(f"Thresholds file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Thresholds file must be a YAML mapping: {path}")
    return ThresholdsConfig.model_validate(raw)


def load_baseline(path: Path) -> EvalReport | None:
    """Load an existing baseline EvalReport JSON file if present, else return None."""
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return EvalReport.model_validate(raw)


def get_git_sha() -> str:
    """Return the current short Git commit SHA, or 'unknown' outside a Git repository."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_config_hash(settings: Settings, *, top_k: int) -> str:
    """Compute a deterministic 16-char hash of active non-secret eval config."""
    payload = {
        "models": settings.models.model_dump(),
        "chunking": settings.chunking.model_dump(),
        "retrieval": {**settings.retrieval.model_dump(), "top_k": top_k},
        "generation": settings.generation.model_dump(),
        "llm_model": settings.llm_model.strip(),
        "judge_model": settings.judge_model.strip(),
        "sources": [
            {"name": s.name, "commit": s.commit}
            for s in settings.ingest.sources
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _check_min(
    *,
    metric: str,
    actual: float,
    minimum: float,
    baseline_value: float | None,
    max_drop: float,
) -> GateCheck:
    delta = (actual - baseline_value) if baseline_value is not None else None
    reasons: list[str] = []
    if actual + 1e-12 < minimum:
        reasons.append(f"{metric}={actual:.3f} < min {minimum:.3f}")
    if baseline_value is not None and (baseline_value - actual) > max_drop + 1e-12:
        reasons.append(
            f"{metric} dropped {baseline_value - actual:.3f} vs baseline "
            f"{baseline_value:.3f} (max drop {max_drop:.3f})"
        )
    return GateCheck(
        metric=metric,
        actual=actual,
        threshold=f">= {minimum:.2f}",
        baseline=baseline_value,
        delta=delta,
        passed=len(reasons) == 0,
        reason="; ".join(reasons),
    )


def _check_max(
    *,
    metric: str,
    actual: float,
    maximum: float,
    baseline_value: float | None,
    unit: str,
    precision: int = 3,
) -> GateCheck:
    delta = (actual - baseline_value) if baseline_value is not None else None
    passed = actual <= maximum + 1e-12
    reason = (
        ""
        if passed
        else f"{metric}={actual:.{precision}f}{unit} > max {maximum:.{precision}f}{unit}"
    )
    return GateCheck(
        metric=metric,
        actual=actual,
        threshold=f"<= {maximum:.{precision}f}{unit}",
        baseline=baseline_value,
        delta=delta,
        passed=passed,
        reason=reason,
    )


def evaluate_gate(
    metrics: EvalMetrics,
    *,
    mode: EvalMode,
    thresholds: ThresholdsConfig,
    baseline: EvalReport | None,
    baseline_path: str | None = None,
) -> GateResult:
    """Evaluate absolute thresholds and baseline regression limits for an eval run."""
    base = baseline.metrics if baseline is not None else None
    max_drop = thresholds.regression.max_metric_drop_vs_baseline

    checks: list[GateCheck] = [
        _check_min(
            metric="hit_at_5",
            actual=metrics.hit_at_5,
            minimum=thresholds.retrieval.hit_at_5_min,
            baseline_value=base.hit_at_5 if base is not None else None,
            max_drop=max_drop,
        ),
        _check_min(
            metric="mrr",
            actual=metrics.mrr,
            minimum=thresholds.retrieval.mrr_min,
            baseline_value=base.mrr if base is not None else None,
            max_drop=max_drop,
        ),
    ]

    if mode in ("generation", "full"):
        if metrics.citation_validity_rate is not None:
            checks.append(
                _check_min(
                    metric="citation_validity_rate",
                    actual=metrics.citation_validity_rate,
                    minimum=thresholds.citations.validity_min,
                    baseline_value=base.citation_validity_rate if base is not None else None,
                    max_drop=max_drop,
                )
            )
        if metrics.refusal_accuracy is not None:
            checks.append(
                _check_min(
                    metric="refusal_accuracy",
                    actual=metrics.refusal_accuracy,
                    minimum=thresholds.refusal.accuracy_min,
                    baseline_value=base.refusal_accuracy if base is not None else None,
                    max_drop=max_drop,
                )
            )

    if mode == "full":
        if metrics.faithfulness is not None:
            checks.append(
                _check_min(
                    metric="faithfulness",
                    actual=metrics.faithfulness,
                    minimum=thresholds.ragas.faithfulness_min,
                    baseline_value=base.faithfulness if base is not None else None,
                    max_drop=max_drop,
                )
            )
        if metrics.answer_relevancy is not None:
            checks.append(
                _check_min(
                    metric="answer_relevancy",
                    actual=metrics.answer_relevancy,
                    minimum=thresholds.ragas.answer_relevancy_min,
                    baseline_value=base.answer_relevancy if base is not None else None,
                    max_drop=max_drop,
                )
            )
        if metrics.context_precision is not None:
            checks.append(
                _check_min(
                    metric="context_precision",
                    actual=metrics.context_precision,
                    minimum=thresholds.ragas.context_precision_min,
                    baseline_value=base.context_precision if base is not None else None,
                    max_drop=max_drop,
                )
            )

    base_p50: float | None = None
    base_p95: float | None = None
    if base is not None:
        if mode == "fast":
            base_p50 = base.retrieval_latency_p50_s
            base_p95 = base.retrieval_latency_p95_s
        else:
            base_p50 = base.latency_p50_s
            base_p95 = base.latency_p95_s

    checks.extend(
        [
            _check_max(
                metric="latency_p50_s",
                actual=metrics.latency_p50_s,
                maximum=thresholds.performance.latency_p50_max_s,
                baseline_value=base_p50,
                unit="s",
                precision=2,
            ),
            _check_max(
                metric="latency_p95_s",
                actual=metrics.latency_p95_s,
                maximum=thresholds.performance.latency_p95_max_s,
                baseline_value=base_p95,
                unit="s",
                precision=2,
            ),
            _check_max(
                metric="cost_per_request_usd",
                actual=metrics.cost_per_request_usd,
                maximum=thresholds.performance.cost_per_request_max_usd,
                baseline_value=base.cost_per_request_usd if base is not None else None,
                unit=" USD",
                precision=4,
            ),
        ]
    )

    failures = [check.reason for check in checks if not check.passed]
    return GateResult(
        passed=len(failures) == 0,
        baseline_path=baseline_path if baseline is not None else None,
        checks=checks,
        failures=failures,
    )


def _format_value(metric: str, value: float | None) -> str:
    if value is None:
        return "—"
    if metric == "cost_per_request_usd":
        return f"${value:.5f}"
    if metric.endswith("_s"):
        return f"{value:.2f}s"
    return f"{value:.3f}"


def _format_delta(metric: str, delta: float | None) -> str:
    if delta is None:
        return "—"
    sign = "+" if delta >= 0 else ""
    if metric == "cost_per_request_usd":
        return f"{sign}${delta:.5f}"
    if metric.endswith("_s"):
        return f"{sign}{delta:.2f}s"
    return f"{sign}{delta:.3f}"


def format_report_markdown(report: EvalReport) -> str:
    """Render an EvalReport and gate checks as a GitHub-Flavored Markdown summary."""
    status = "PASS" if (report.gate is None or report.gate.passed) else "FAIL"
    lines = [
        f"## Ask My Docs — `eval-{report.mode}` ({status})",
        "",
        (
            f"- **Git SHA:** `{report.git_sha}` | **Config hash:** `{report.config_hash}` | "
            f"**k:** `{report.k}` | **Questions:** `{report.num_answerable}` answerable, "
            f"`{report.num_unanswerable}` unanswerable"
        ),
        f"- **Timestamp (UTC):** `{report.timestamp_utc}`",
    ]
    if report.gate is not None and report.gate.baseline_path:
        lines.append(f"- **Baseline:** `{report.gate.baseline_path}`")
    lines.extend(
        [
            "",
            "| Metric | Actual | Threshold | Baseline | Delta | Status |",
            "|---|---:|---|---:|---:|---|",
        ]
    )
    if report.gate is not None:
        for check in report.gate.checks:
            badge = "PASS" if check.passed else "FAIL"
            lines.append(
                f"| `{check.metric}` | {_format_value(check.metric, check.actual)} | "
                f"{check.threshold} | {_format_value(check.metric, check.baseline)} | "
                f"{_format_delta(check.metric, check.delta)} | {badge} |"
            )

    if report.ragas_summary is not None:
        lines.extend(
            [
                "",
                (
                    f"**Ragas cache:** {report.ragas_summary.get('cache_hits', 0)} hits / "
                    f"{report.ragas_summary.get('cache_misses', 0)} misses "
                    f"({report.ragas_summary.get('num_samples', 0)} samples)"
                ),
            ]
        )

    if report.gate is not None and report.gate.failures:
        lines.extend(["", "### Gate failures"])
        for reason in report.gate.failures:
            lines.append(f"- {reason}")

    return "\n".join(lines) + "\n"


def write_eval_report(report: EvalReport, reports_dir: Path) -> tuple[Path, Path]:
    """Write reports/eval_<sha>.json and reports/eval_<sha>.md and return both paths."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eval_{report.git_sha}"
    json_path = reports_dir / f"{stem}.json"
    md_path = reports_dir / f"{stem}.md"
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_report_markdown(report), encoding="utf-8")
    return json_path, md_path
