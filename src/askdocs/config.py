"""Validated configuration loaded from environment, .env, and config/app.yaml."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)


class ModelConfig(BaseModel):
    """Local model identifiers; models are loaded in later milestones."""

    model_config = ConfigDict(extra="forbid")
    embedding: str = Field(min_length=1)
    reranker: str = Field(min_length=1)


class ChunkingConfig(BaseModel):
    """Token budget and overlap for future ingestion."""

    model_config = ConfigDict(extra="forbid")
    size_tokens: int = Field(gt=0)
    overlap_tokens: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_overlap(self) -> Self:
        """Require overlap to leave room for new tokens in each chunk."""
        if self.overlap_tokens >= self.size_tokens:
            raise ValueError("overlap_tokens must be smaller than size_tokens")
        return self


class RetrievalConfig(BaseModel):
    """Candidate counts, RRF constant, and reranker batch sizing."""

    model_config = ConfigDict(extra="forbid")
    bm25_top_n: int = Field(gt=0)
    dense_top_n: int = Field(gt=0)
    fusion_top_m: int = Field(gt=0)
    top_k: int = Field(gt=0)
    rrf_k: int = Field(gt=0)
    rerank_batch_size: int = Field(default=32, gt=0)


class GenerationConfig(BaseModel):
    """Grounded generation, confidence gate, and citation validation settings."""

    model_config = ConfigDict(extra="forbid")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    timeout_s: float = Field(default=30.0, gt=0.0)
    api_max_retries: int = Field(default=5, ge=0)
    max_retries: int = Field(default=1, ge=0)
    min_rerank_score: float = Field(default=2.0)
    min_quote_chars: int = Field(default=12, gt=0)
    quote_match_threshold: float = Field(default=0.90, gt=0.0, le=1.0)


class CorpusSourceConfig(BaseModel):
    """Pinned upstream documentation source definition."""

    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    repo: str = Field(min_length=1)
    commit: str = Field(min_length=7)
    upstream_root: str = Field(min_length=1)
    manifest: str = Field(min_length=1)
    local_root: str = Field(min_length=1)


class IngestConfig(BaseModel):
    """Corpus paths, indexing targets, and pinned source metadata."""

    model_config = ConfigDict(extra="forbid")
    corpus_dir: str = Field(min_length=1)
    index_dir: str = Field(min_length=1)
    qdrant_collection: str = Field(min_length=1)
    embedding_batch_size: int = Field(gt=0)
    qdrant_upsert_batch_size: int = Field(gt=0)
    sources: list[CorpusSourceConfig] = Field(min_length=1)


class EvalConfig(BaseModel):
    """Evaluation dataset paths, disk cache, and Ragas judge controls."""

    model_config = ConfigDict(extra="forbid")
    golden_path: str = Field(min_length=1)
    thresholds_path: str = Field(default="config/thresholds.yaml", min_length=1)
    baseline_path: str = Field(default="reports/baseline.json", min_length=1)
    reports_dir: str = Field(default="reports", min_length=1)
    cache_dir: str = Field(default="data/eval/.cache", min_length=1)
    ragas_max_samples: int = Field(default=30, gt=0)
    judge_timeout_s: float = Field(default=60.0, gt=0.0)
    judge_max_retries: int = Field(default=5, ge=0)


class ObservabilityConfig(BaseModel):
    """Langfuse tracing and per-request observability settings."""

    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    flush_on_request: bool = True
    environment: str = Field(default="local", min_length=1)
    sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)


class Settings(BaseSettings):
    """Runtime settings; instantiate from the repository working directory."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        yaml_file="config/app.yaml",
        yaml_file_encoding="utf-8",
        extra="forbid",
    )

    models: ModelConfig
    chunking: ChunkingConfig
    retrieval: RetrievalConfig
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    ingest: IngestConfig
    eval: EvalConfig
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    llm_base_url: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = ""
    judge_base_url: str = ""
    judge_api_key: SecretStr = SecretStr("")
    judge_model: str = ""
    llm_price_input_per_m: float = Field(ge=0)
    llm_price_output_per_m: float = Field(ge=0)
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_base_url: str = ""
    qdrant_url: str = "http://localhost:6333"

    @property
    def effective_langfuse_host(self) -> str:
        """Resolve Langfuse base URL from LANGFUSE_BASE_URL or legacy LANGFUSE_HOST."""
        raw = self.langfuse_base_url.strip() or self.langfuse_host.strip()
        return raw.rstrip("/")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Prefer explicit arguments, environment and .env over YAML defaults."""
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )
