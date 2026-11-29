"""Static checks that keep CI, containers and developer tooling honest.

These tests never build an image or call the network: they parse the YAML,
inspect the Dockerfile and verify that the documented Makefile targets and
environment variables exist.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

from nexora.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_compose_yaml_parses() -> None:
    data = yaml.safe_load(_read("docker-compose.yml"))
    assert isinstance(data, dict)
    assert set(data["services"]) == {"api", "ui"}
    assert "nexora-data" in data["volumes"]
    assert data["services"]["ui"]["depends_on"]["api"]["condition"] == "service_healthy"
    assert data["services"]["api"]["ports"] == ["8000:8000"]


def test_ci_yaml_parses() -> None:
    data = yaml.safe_load(_read(".github/workflows/ci.yml"))
    assert isinstance(data, dict)
    assert {"lint", "test", "docker"} <= set(data["jobs"])
    # PyYAML 1.1 resolves the YAML 1.2 key `on` to boolean True.
    triggers = data.get("on", data.get(True))
    assert "pull_request" in triggers
    assert "main" in triggers["push"]["branches"]
    assert "develop" in triggers["push"]["branches"]


def test_dockerfile_has_hardening_primitives() -> None:
    text = _read("Dockerfile")
    assert re.search(r"^USER\s+(?!root\b)\S+", text, re.M), "missing non-root USER"
    assert re.search(r"^HEALTHCHECK\b", text, re.M), "missing HEALTHCHECK"
    assert re.search(r"^EXPOSE\s+8000\s*$", text, re.M), "missing EXPOSE 8000"
    assert "127.0.0.1:8000/health" in text
    assert "FROM python:3.12-slim AS builder" in text


def test_env_example_documents_every_settings_field() -> None:
    documented = set(re.findall(r"^(NEXORA_[A-Z0-9_]+)=", _read(".env.example"), re.M))
    fields = {f"NEXORA_{name.upper()}" for name in Settings.model_fields}
    # trace_dir is a property backed by NEXORA_TRACE_DIR, not a model field.
    property_backed = {"NEXORA_TRACE_DIR"}
    assert documented == fields | property_backed
    assert re.search(r"^NEXORA_EMBEDDING_BACKEND=auto\s*$", _read(".env.example"), re.M)


def test_dockerignore_excludes_secrets_and_caches() -> None:
    entries = {
        line.strip()
        for line in _read(".dockerignore").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert {".env", ".venv", "data/uploads/", "data/index/", "reports/"} <= entries
    assert "frontend/" not in entries, "the ui service needs the frontend mount"


def test_makefile_documented_targets_exist() -> None:
    text = _read("Makefile")
    all_targets = set(re.findall(r"^([A-Za-z0-9_-]+):", text, re.M))
    documented = set(re.findall(r"^([A-Za-z0-9_-]+):.*## ", text, re.M))
    assert documented
    assert documented <= all_targets
    assert {"help", "lint", "test-fast", "doctor", "demo", "check"} <= documented

    phony_match = re.search(r"^\.PHONY:(?:[^\n]*\\\n)*[^\n]*$", text, re.M)
    assert phony_match is not None
    phony = set(phony_match.group(0).replace("\\\n", " ").split()[1:])
    assert documented <= phony


def test_dev_check_json_runs_offline() -> None:
    local_python = (
        ROOT
        / ".venv"
        / ("Scripts" if sys.platform == "win32" else "bin")
        / ("python.exe" if sys.platform == "win32" else "python")
    )
    # CI installs system-wide with uv and has no .venv; use the local venv when
    # it exists, otherwise the active interpreter.
    python = str(local_python) if local_python.is_file() else sys.executable
    result = subprocess.run(
        [python, str(ROOT / "scripts" / "dev_check.py"), "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["hard_failures"] == []
    assert payload["providers"]["mock"] is True

    secrets = {value for key, value in os.environ.items() if key.endswith("_API_KEY") and value}
    assert not any(secret in result.stdout for secret in secrets), "dev_check leaked a key"
