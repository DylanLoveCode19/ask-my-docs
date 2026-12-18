"""Offline acceptance checks for the M0 scaffold."""

import os
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile

import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from askdocs.config import Settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Load checked-in defaults without reading developer credentials."""
    for name in list(os.environ):
        if name.lower().split("__", maxsplit=1)[0] in Settings.model_fields:
            monkeypatch.delenv(name)
    (tmp_path / "config").mkdir()
    copyfile(ROOT / "config/app.yaml", tmp_path / "config/app.yaml")
    monkeypatch.chdir(tmp_path)


def test_package_and_api_import_without_services() -> None:
    assert version("askdocs")
    for package in ("ingest", "retrieval", "generation", "obs", "api", "evals"):
        assert import_module(f"askdocs.{package}")
    assert isinstance(import_module("askdocs.api.main").app, FastAPI)


def test_defaults_load_without_credentials() -> None:
    settings = Settings()
    assert settings.models.embedding
    assert settings.models.reranker
    assert settings.chunking.size_tokens > settings.chunking.overlap_tokens
    assert settings.retrieval.top_k > 0
    assert settings.ingest.qdrant_collection
    assert len(settings.ingest.sources) == 2
    assert settings.eval.golden_path == "data/eval/golden.jsonl"
    assert settings.llm_api_key.get_secret_value() == ""
    assert settings.llm_model == ""


def test_environment_overrides_dotenv_and_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    Path(".env").write_text(
        "LLM_MODEL=dotenv-model\nLLM_PRICE_INPUT_PER_M=1.5\n", encoding="utf-8"
    )
    monkeypatch.setenv("LLM_MODEL", "environment-model")
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_M", "2.5")
    settings = Settings()
    assert settings.llm_model == "environment-model"
    assert settings.llm_price_input_per_m == 2.5


def test_dotenv_and_secret_redaction() -> None:
    Path(".env").write_text(
        "LLM_API_KEY=unit-test-secret\nLLM_PRICE_INPUT_PER_M=1.5\n",
        encoding="utf-8",
    )
    settings = Settings()
    assert settings.llm_api_key.get_secret_value() == "unit-test-secret"
    assert "unit-test-secret" not in repr(settings)
    assert settings.llm_price_input_per_m == 1.5


@pytest.mark.parametrize("overlap", [-1, 128, 129])
def test_invalid_chunk_overlap_is_rejected(overlap: int) -> None:
    with pytest.raises(ValidationError):
        Settings(chunking={"size_tokens": 128, "overlap_tokens": overlap})


def test_invalid_retrieval_count_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVAL__TOP_K", "0")
    with pytest.raises(ValidationError):
        Settings()


def test_negative_price_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_M", "-1")
    with pytest.raises(ValidationError):
        Settings()


def test_invalid_ingest_batch_size_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INGEST__EMBEDDING_BATCH_SIZE", "0")
    with pytest.raises(ValidationError):
        Settings()


def test_invalid_rerank_batch_size_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RETRIEVAL__RERANK_BATCH_SIZE", "0")
    with pytest.raises(ValidationError):
        Settings()


def test_invalid_generation_config_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENERATION__QUOTE_MATCH_THRESHOLD", "1.5")
    with pytest.raises(ValidationError):
        Settings()

    monkeypatch.delenv("GENERATION__QUOTE_MATCH_THRESHOLD")
    monkeypatch.setenv("GENERATION__MAX_TOKENS", "0")
    with pytest.raises(ValidationError):
        Settings()


def test_langfuse_base_url_and_host_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    default_settings = Settings()
    assert default_settings.effective_langfuse_host == "https://cloud.langfuse.com"

    Path(".env").write_text(
        "LANGFUSE_BASE_URL=https://us.cloud.langfuse.com/\n",
        encoding="utf-8",
    )
    base_url_settings = Settings()
    assert base_url_settings.effective_langfuse_host == "https://us.cloud.langfuse.com"

    monkeypatch.setenv("LANGFUSE_BASE_URL", "")
    monkeypatch.setenv("LANGFUSE_HOST", "https://eu.cloud.langfuse.com/")
    host_settings = Settings()
    assert host_settings.effective_langfuse_host == "https://eu.cloud.langfuse.com"


def test_invalid_observability_config_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OBSERVABILITY__SAMPLE_RATE", "1.5")
    with pytest.raises(ValidationError):
        Settings()


def test_invalid_eval_config_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVAL__RAGAS_MAX_SAMPLES", "0")
    with pytest.raises(ValidationError):
        Settings()
