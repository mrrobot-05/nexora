"""Central configuration for Nexora.

A single :class:`Settings` object reads all ``NEXORA_*`` environment variables and
``.env`` file values. Every field has a default so the application runs with zero
configuration. Derived filesystem paths are created lazily on first access.

Use :func:`get_settings` (cached) in production and :func:`reset_settings_cache`
in tests after mutating the environment.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# Providers whose availability depends on a configured API key.
_KEY_FIELDS: dict[str, str] = {
    "gemini": "gemini_api_key",
    "openrouter": "openrouter_api_key",
    "opencode": "opencode_api_key",
    "nvidia": "nvidia_api_key",
}
ALL_PROVIDERS = ("gemini", "openrouter", "opencode", "nvidia", "mock")


class Settings(BaseSettings):
    """Application settings, populated from environment / ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="NEXORA_",
        extra="ignore",
    )

    # --- application -----------------------------------------------------
    app_name: str = "Nexora"
    environment: Literal["dev", "test", "prod"] = "dev"
    debug: bool = False

    data_dir: Path = Path("data")

    # --- API -------------------------------------------------------------
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"
    cors_origins: list[str] = ["http://localhost:8501"]

    # --- uploads ---------------------------------------------------------
    max_upload_mb: int = 25
    allowed_extensions: list[str] = [".pdf", ".docx", ".txt", ".md", ".html", ".htm"]

    # --- chunking --------------------------------------------------------
    chunk_size: int = 800
    chunk_overlap: int = 120
    min_chunk_chars: int = 40

    # --- embeddings ------------------------------------------------------
    embedding_backend: Literal["sentence_transformers", "hash", "auto"] = "auto"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = 32

    # --- vector store ----------------------------------------------------
    vector_store: Literal["chroma"] = "chroma"
    collection_name: str = "nexora_chunks"

    # --- retrieval -------------------------------------------------------
    dense_top_k: int = 20
    sparse_top_k: int = 20
    final_top_k: int = 6
    rrf_k: int = 60
    enable_rerank: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- LLM -------------------------------------------------------------
    llm_primary: str = "gemini"
    llm_fallback: list[str] = ["openrouter", "opencode", "nvidia", "mock"]
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024
    llm_timeout_s: int = 60
    llm_max_retries: int = 2
    llm_cache_enabled: bool = True

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.0-flash"

    openrouter_api_key: str | None = None
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    opencode_api_key: str | None = None
    opencode_base_url: str = "https://opencode.ai/zen/v1"
    opencode_model: str = "grok-code"

    nvidia_api_key: str | None = None
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_model: str = "meta/llama-3.1-70b-instruct"

    # --- rate limiting ---------------------------------------------------
    rate_limit_per_minute: int = 30
    rate_limit_burst: int = 10

    # --- workflow --------------------------------------------------------
    max_graph_retrieval_loops: int = 2
    enable_query_rewrite: bool = True

    # --- logging ---------------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = True

    # --- derived paths ---------------------------------------------------
    def _subdir(self, name: str) -> Path:
        path = self.data_dir / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def uploads_dir(self) -> Path:
        """Writable directory for uploaded source documents."""
        return self._subdir("uploads")

    @property
    def index_dir(self) -> Path:
        """Writable directory for Chroma and BM25 index artifacts."""
        return self._subdir("index")

    @property
    def db_path(self) -> Path:
        """Path to the SQLite database (its parent is created on access)."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / "nexora.db"

    @property
    def cache_dir(self) -> Path:
        """Writable directory for LLM response cache entries."""
        return self._subdir("cache")

    @property
    def trace_dir(self) -> Path:
        """Writable directory for trace/span records.

        Honors ``NEXORA_TRACE_DIR`` when set, otherwise uses ``<data_dir>/traces``.
        """
        override = os.getenv("NEXORA_TRACE_DIR")
        if override:
            path = Path(override)
            path.mkdir(parents=True, exist_ok=True)
            return path
        return self._subdir("traces")

    # --- safe serialization ---------------------------------------------
    def redacted(self) -> dict[str, Any]:
        """Return a dict of all settings safe to log (API keys never exposed)."""
        data = self.model_dump(mode="json")
        for key in data:
            if key.endswith("_api_key"):
                data[key] = "set" if getattr(self, key) else "unset"
        return data

    def provider_availability(self) -> dict[str, bool]:
        """Map each known LLM provider to whether it can be used right now.

        ``mock`` is always available; other providers require a configured key.
        Providers listed in the fallback chain are included even if unknown.
        """
        providers = list(ALL_PROVIDERS)
        for name in (self.llm_primary, *self.llm_fallback):
            if name not in providers:
                providers.append(name)
        availability: dict[str, bool] = {}
        for name in providers:
            if name == "mock":
                availability[name] = True
            elif name in _KEY_FIELDS:
                availability[name] = bool(getattr(self, _KEY_FIELDS[name]))
            else:
                availability[name] = False
        return availability


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide cached settings instance."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear the settings cache (call after changing environment in tests)."""
    get_settings.cache_clear()
