"""Regression tests for the repository's own quality gates.

Each test invokes the tool through the current interpreter (``python -m ...``)
so it checks exactly the environment running the suite. A missing tool skips
with an explicit reason instead of failing, which keeps minimal installs green.
No network access is needed by any of these checks.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("src", "tests", "frontend", "scripts")
TIMEOUT = 180
# Mirror the Makefile: make the package importable regardless of how pytest was
# launched (pytest's `pythonpath` ini option only affects this process).
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}


def _tool_available(module: str) -> bool:
    """Return whether ``python -m <module>`` can be started here."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", module, "--version"],
            cwd=ROOT,
            env=ENV,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _run(module: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=ROOT,
        env=ENV,
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
    )


def test_ruff_check_passes() -> None:
    if not _tool_available("ruff"):
        pytest.skip("ruff is not installed in this environment")
    result = _run("ruff", "check", *TARGETS)
    assert result.returncode == 0, f"ruff check failed:\n{result.stdout}\n{result.stderr}"


def test_ruff_format_check_passes() -> None:
    if not _tool_available("ruff"):
        pytest.skip("ruff is not installed in this environment")
    result = _run("ruff", "format", "--check", *TARGETS)
    assert result.returncode == 0, f"ruff format --check failed:\n{result.stdout}\n{result.stderr}"


def test_mypy_passes() -> None:
    if not _tool_available("mypy"):
        pytest.skip("mypy is not installed in this environment")
    result = _run("mypy", "src")
    assert result.returncode == 0, f"mypy src failed:\n{result.stdout}\n{result.stderr}"
