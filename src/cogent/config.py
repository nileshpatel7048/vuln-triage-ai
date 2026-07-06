"""Typed configuration with layered sources and fail-fast validation.

Load order (highest priority first): process env  >  .env  >  config.yaml  >
field defaults. So an operator can set a baseline in config.yaml and override
per-environment with env vars, without editing code.

Enum-like fields are validated at construction (bad values raise immediately),
and `validate_runtime()` performs the checks that need the filesystem (data files
present, cache writable) and logs the fully-resolved config at startup.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

# Repo root = three levels up from this file (src/cogent/config.py).
REPO_ROOT = Path(__file__).resolve().parents[2]

# Load .env into os.environ once, at import. pydantic-settings reads .env for our
# own Settings, but the Anthropic SDK reads os.environ directly, so this bridges
# ANTHROPIC_API_KEY (and any other .env vars) to processes/SDKs that expect them.
try:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except Exception:  # dotenv is optional; env vars still work without a .env file
    pass

logger = logging.getLogger("cogent")

RetrieverBackend = Literal["memory", "faiss"]
RerankStrategy = Literal["llm", "heuristic", "off"]
IndexGranularity = Literal["cve", "finding"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="COGENT_",
        extra="ignore",
        yaml_file=str(REPO_ROOT / "config.yaml"),
    )

    # --- LLM (Claude) ---
    anthropic_api_key: str = ""
    model: str = "claude-sonnet-5"
    llm_max_tokens: int = 1500

    # --- Embeddings (local) ---
    embed_model: str = "BAAI/bge-small-en-v1.5"

    # --- Data / cache paths ---
    data_dir: str = "sample_data"
    index_cache: str = ".index_cache"

    # --- Retrieval knobs ---
    retriever_backend: RetrieverBackend = "memory"
    rerank_strategy: RerankStrategy = "llm"
    index_granularity: IndexGranularity = "cve"
    chunk_size: int = 900
    chunk_overlap: int = 120
    default_top_k: int = 5
    candidate_k: int = 20
    rrf_k: int = 60

    # --- Ops ---
    log_level: str = "INFO"

    # Layer in config.yaml between env/.env (higher) and defaults (lower).
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )

    @field_validator("chunk_size", "chunk_overlap", "default_top_k", "candidate_k", "rrf_k")
    @classmethod
    def _positive(cls, v: int, info):
        if v < 0:
            raise ValueError(f"{info.field_name} must be >= 0, got {v}")
        return v

    @field_validator("log_level")
    @classmethod
    def _valid_level(cls, v: str):
        if v.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"invalid log_level: {v}")
        return v.upper()

    # --- derived paths ---
    @property
    def data_path(self) -> Path:
        p = Path(self.data_dir)
        return p if p.is_absolute() else REPO_ROOT / p

    @property
    def cache_path(self) -> Path:
        p = Path(self.index_cache)
        return p if p.is_absolute() else REPO_ROOT / p

    @property
    def has_llm(self) -> bool:
        import os

        return bool(self.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def resolved(self) -> dict:
        """Non-secret view of the effective config, for logging/auditing."""
        return {
            "model": self.model,
            "embed_model": self.embed_model,
            "retriever_backend": self.retriever_backend,
            "rerank_strategy": self.rerank_strategy,
            "index_granularity": self.index_granularity,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "default_top_k": self.default_top_k,
            "candidate_k": self.candidate_k,
            "rrf_k": self.rrf_k,
            "data_dir": str(self.data_path),
            "index_cache": str(self.cache_path),
            "llm_enabled": self.has_llm,
            "log_level": self.log_level,
        }

    def validate_runtime(self, require_data: bool = True) -> "Settings":
        """Filesystem-level checks that can't run at construction. Fail fast."""
        if require_data:
            for fname in ("vulns_data_scrubbed.json", "asset_data_scrubbed.json"):
                if not (self.data_path / fname).exists():
                    raise FileNotFoundError(
                        f"required data file missing: {self.data_path / fname}. "
                        f"Set COGENT_DATA_DIR to the data location, or place the "
                        f"sample data files there."
                    )
        # cache dir must be creatable/writable
        try:
            self.cache_path.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise OSError(f"index cache path not writable: {self.cache_path} ({e})")
        if self.rerank_strategy == "llm" and not self.has_llm:
            logger.warning(
                "rerank_strategy='llm' but no ANTHROPIC_API_KEY set — reranking will "
                "fall back to the heuristic strategy."
            )
        return self


def setup_logging(level: str | None = None) -> None:
    logging.basicConfig(
        level=(level or get_settings().log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
