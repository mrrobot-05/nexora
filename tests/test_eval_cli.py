"""Smoke tests for the evaluation CLI: importable, --help and argument parsing."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts" / "run_eval.py"


@pytest.fixture(scope="module")
def cli_module():
    name = "_nexora_run_eval_cli_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, CLI)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        pytest.fail(f"cannot import {CLI}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_cli_imports_cleanly(cli_module) -> None:
    assert callable(cli_module.main) and callable(cli_module.build_parser)
    assert cli_module.DEFAULT_DATASET.is_file()


def test_cli_help_exits_zero_and_lists_flags(cli_module, capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli_module.main(["--help"])
    assert excinfo.value.code == 0
    output = capsys.readouterr().out
    for flag in (
        "--dataset",
        "--limit",
        "--tag",
        "--difficulty",
        "--concurrency",
        "--provider",
        "--seed-demo",
        "--fail-under",
        "--fail-metric",
        "--json",
    ):
        assert flag in output


def test_cli_parser_defaults_and_filters(cli_module) -> None:
    parser = cli_module.build_parser()
    defaults = parser.parse_args([])
    assert defaults.limit is None and defaults.concurrency == 1
    assert defaults.fail_metric == "recall@k" and defaults.fail_under == 0.0
    assert defaults.provider is None and defaults.seed_demo is False
    parsed = parser.parse_args(
        [
            "--tag",
            "security",
            "--tag",
            "abstain",
            "--difficulty",
            "hard",
            "--limit",
            "5",
            "--concurrency",
            "2",
            "--json",
            "--quiet",
        ]
    )
    assert parsed.tag == ["security", "abstain"]
    assert parsed.difficulty == ["hard"]
    assert (parsed.limit, parsed.concurrency, parsed.json, parsed.quiet) == (5, 2, True, True)


def test_cli_rejects_invalid_concurrency(cli_module) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli_module.main(["--concurrency", "3"])
    assert excinfo.value.code == 2


def test_cli_missing_dataset_reports_error(
    cli_module, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    code = cli_module.main(["--dataset", str(tmp_path / "absent.jsonl")])
    assert code == 2
    assert "FAILED" in capsys.readouterr().err


def test_format_value_handles_unavailable_metrics(cli_module) -> None:
    assert cli_module._format_value(None) == "unavailable"
    assert cli_module._format_value(0.5) == "0.5000"
    assert cli_module._format_value(True) == "yes"
