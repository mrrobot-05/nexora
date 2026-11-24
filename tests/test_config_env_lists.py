"""List-valued settings accept comma-separated strings as well as JSON arrays.

Regression: ``NEXORA_LLM_FALLBACK=mock`` used to crash at startup because
pydantic-settings decoded every ``list[str]`` field as JSON. The three affected
fields now opt out of that decode and share one permissive validator.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

from nexora.config import Settings, get_settings, reset_settings_cache

LIST_FIELDS = ("llm_fallback", "cors_origins", "allowed_extensions")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch):
    """Isolate every NEXORA_* variable and the cached Settings instance."""
    for name in list(os.environ):
        if name.startswith("NEXORA_"):
            monkeypatch.delenv(name)
    reset_settings_cache()
    yield
    reset_settings_cache()


@pytest.mark.parametrize("field", LIST_FIELDS)
def test_plain_comma_separated_env_value(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    monkeypatch.setenv(f"NEXORA_{field.upper()}", "alpha,beta,gamma")
    settings = Settings()
    assert getattr(settings, field) == ["alpha", "beta", "gamma"]


@pytest.mark.parametrize("field", LIST_FIELDS)
def test_json_array_env_value(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    monkeypatch.setenv(f"NEXORA_{field.upper()}", '["alpha", "beta"]')
    settings = Settings()
    assert getattr(settings, field) == ["alpha", "beta"]


@pytest.mark.parametrize("field", LIST_FIELDS)
def test_bracketed_non_json_env_value(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    monkeypatch.setenv(f"NEXORA_{field.upper()}", "[alpha, beta]")
    settings = Settings()
    assert getattr(settings, field) == ["alpha", "beta"]


@pytest.mark.parametrize("field", LIST_FIELDS)
def test_single_value_and_spaces_are_trimmed(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    monkeypatch.setenv(f"NEXORA_{field.upper()}", " alpha , , beta ")
    assert getattr(Settings(), field) == ["alpha", "beta"]
    monkeypatch.setenv(f"NEXORA_{field.upper()}", "mock")
    assert getattr(Settings(), field) == ["mock"]


@pytest.mark.parametrize("field", LIST_FIELDS)
def test_empty_env_value_is_an_empty_list(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    monkeypatch.setenv(f"NEXORA_{field.upper()}", "")
    assert getattr(Settings(), field) == []


@pytest.mark.parametrize("field", LIST_FIELDS)
def test_real_sequence_is_accepted_programmatically(field: str) -> None:
    values: dict[str, Any] = {field: [" alpha ", "", "beta"]}
    settings = Settings(**values)
    assert getattr(settings, field) == ["alpha", "beta"]


def test_llm_fallback_mock_boots_settings_and_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEXORA_LLM_FALLBACK", "mock")
    assert Settings().llm_fallback == ["mock"]
    assert get_settings().llm_fallback == ["mock"]  # cached instance boots too


def test_defaults_are_unchanged_when_the_variables_are_absent() -> None:
    settings = Settings()
    assert settings.llm_fallback == ["openrouter", "opencode", "nvidia", "mock"]
    assert settings.cors_origins == ["http://localhost:8501"]
    assert settings.allowed_extensions == [".pdf", ".docx", ".txt", ".md", ".html", ".htm"]


def test_allowed_extensions_are_not_normalized(monkeypatch: pytest.MonkeyPatch) -> None:
    """security.validate_upload lowercases suffixes; config must preserve values."""
    monkeypatch.setenv("NEXORA_ALLOWED_EXTENSIONS", "PDF, .txt")
    assert Settings().allowed_extensions == ["PDF", ".txt"]
