"""Verified default model names (no network calls)."""

from __future__ import annotations

from nexora.config import Settings


def test_gemini_default_is_the_verified_full_run_model(monkeypatch) -> None:
    monkeypatch.delenv("NEXORA_GEMINI_MODEL", raising=False)
    settings = Settings(_env_file=None)
    assert settings.gemini_model == "gemini-3.1-flash-lite"


def test_gemini_model_can_be_overridden_by_environment(monkeypatch) -> None:
    monkeypatch.setenv("NEXORA_GEMINI_MODEL", "gemini-3.5-flash-lite")
    assert Settings(_env_file=None).gemini_model == "gemini-3.5-flash-lite"


def test_nvidia_default_is_documented_eol_value(monkeypatch) -> None:
    monkeypatch.delenv("NEXORA_NVIDIA_MODEL", raising=False)
    assert Settings(_env_file=None).nvidia_model == "meta/llama-3.1-70b-instruct"
