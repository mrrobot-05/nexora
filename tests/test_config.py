"""Tests for nexora.config settings, env overrides and safe serialization."""

from __future__ import annotations

import os

from nexora.config import Settings, get_settings, reset_settings_cache


def _clear_nexora_env(monkeypatch) -> None:
    for name in list(os.environ):
        if name.startswith("NEXORA_"):
            monkeypatch.delenv(name)


def test_defaults_load_with_no_env(monkeypatch):
    _clear_nexora_env(monkeypatch)
    s = Settings()  # no .env file exists in a clean checkout
    assert s.app_name == "Nexora"
    assert s.environment == "dev"
    assert s.debug is False
    assert s.api_host == "127.0.0.1"
    assert s.api_port == 8000
    assert s.api_base_url == "http://127.0.0.1:8000"
    assert s.cors_origins == ["http://localhost:8501"]
    assert s.max_upload_mb == 25
    assert s.allowed_extensions == [".pdf", ".docx", ".txt", ".md", ".html", ".htm"]
    assert (s.chunk_size, s.chunk_overlap, s.min_chunk_chars) == (800, 120, 40)
    assert s.embedding_backend == "auto"
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.embedding_dim == 384
    assert s.vector_store == "chroma"
    assert s.collection_name == "nexora_chunks"
    assert (s.dense_top_k, s.sparse_top_k, s.final_top_k, s.rrf_k) == (20, 20, 6, 60)
    assert s.enable_rerank is False
    assert s.llm_primary == "gemini"
    assert s.llm_fallback == ["openrouter", "opencode", "nvidia", "mock"]
    assert s.llm_temperature == 0.1
    assert s.llm_max_tokens == 1024
    assert s.max_graph_retrieval_loops == 2
    assert s.log_level == "INFO"
    assert s.log_json is True


def test_env_prefix_override(monkeypatch):
    _clear_nexora_env(monkeypatch)
    monkeypatch.setenv("NEXORA_APP_NAME", "CustomNexora")
    monkeypatch.setenv("NEXORA_FINAL_TOP_K", "9")
    monkeypatch.setenv("NEXORA_DEBUG", "true")
    monkeypatch.setenv("NEXORA_CORS_ORIGINS", '["http://example.com"]')
    s = Settings()
    assert s.app_name == "CustomNexora"
    assert s.final_top_k == 9
    assert s.debug is True
    assert s.cors_origins == ["http://example.com"]


def test_redacted_hides_keys():
    s = Settings(gemini_api_key="super-secret", openrouter_api_key="another-secret")
    data = s.redacted()
    assert data["gemini_api_key"] == "set"
    assert data["openrouter_api_key"] == "set"
    assert data["nvidia_api_key"] == "unset"
    assert "super-secret" not in str(data)
    assert "another-secret" not in str(data)


def test_derived_dirs_are_created(tmp_settings):
    s = tmp_settings
    assert s.uploads_dir.is_dir()
    assert s.index_dir.is_dir()
    assert s.cache_dir.is_dir()
    assert s.trace_dir.is_dir()
    assert s.db_path.parent.is_dir()
    assert s.db_path.name.endswith(".db")


def test_provider_availability():
    s = Settings()
    availability = s.provider_availability()
    assert availability["mock"] is True
    assert availability["gemini"] is False
    s2 = Settings(gemini_api_key="key")
    assert s2.provider_availability()["gemini"] is True


def test_get_settings_is_cached_and_resettable(monkeypatch):
    _clear_nexora_env(monkeypatch)
    reset_settings_cache()
    first = get_settings()
    assert get_settings() is first
    reset_settings_cache()
    assert get_settings() is not first
    reset_settings_cache()
