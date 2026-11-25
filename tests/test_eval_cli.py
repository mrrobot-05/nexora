"""Smoke tests for the evaluation CLI: importable, --help and argument parsing."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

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
        "--ids",
        "--concurrency",
        "--provider",
        "--seed-demo",
        "--fail-under",
        "--fail-metric",
        "--fail-on-contamination",
        "--retry-degraded",
        "--retry-delay",
        "--json",
    ):
        assert flag in output


def test_cli_parser_defaults_and_filters(cli_module) -> None:
    parser = cli_module.build_parser()
    defaults = parser.parse_args([])
    assert defaults.limit is None and defaults.concurrency == 1
    assert defaults.ids is None
    assert defaults.fail_metric == "recall@k" and defaults.fail_under == 0.0
    assert defaults.provider is None and defaults.seed_demo is False
    assert defaults.fail_on_contamination is False
    assert defaults.retry_degraded == 0 and defaults.retry_delay == 20.0
    parsed = parser.parse_args(
        [
            "--tag",
            "security",
            "--tag",
            "abstain",
            "--difficulty",
            "hard",
            "--ids",
            "q001,q003",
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
    assert parsed.ids == "q001,q003"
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


def test_cli_human_banner_on_contaminated_report(
    cli_module, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    report = SimpleNamespace(
        name="dirty",
        run_id="test-run",
        cases=1,
        duration_ms=1.0,
        metrics={"answered": 1, "abstained": 0, "errors": 0},
        per_item=[],
        contaminated=True,
        contamination_reason="1 case(s) answered by mock: q001",
        provider_mix={"mock": 1},
    )
    cli_module._print_human(report, tmp_path / "report.json", "golden.jsonl", "recall@k")
    out = capsys.readouterr().out
    assert "!! METRICS ARE CONTAMINATED:" in out
    assert "Do not cite these numbers as model quality." in out
    assert "provider mix: {'mock': 1}" in out


def test_cli_fail_on_contamination_exits_nonzero_and_reports_fields(
    cli_module,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    from nexora.config import Settings
    from nexora.models import Citation, QueryResponse, ValidationResult

    response = QueryResponse(
        answer="Refunds are available within 30 days.",
        citations=[
            Citation(index=1, chunk_id="b", doc_id="doc1", filename="faq.txt", quote="30 days")
        ],
        confidence=0.8,
        abstained=False,
        validation=ValidationResult(passed=True, quote_match_ratio=1.0),
        trace_id="tr_mock",
    )

    class FakeGraph:
        async def answer(self, request):  # noqa: ANN001 - test double
            return response

    class FakeRepo:
        def get_trace(self, trace_id: str) -> dict:
            return {"provider": "mock", "graph_trace": {"retrieved_chunk_ids": ["b"]}}

        def save_eval_run(self, *args, **kwargs):  # noqa: ANN002, ANN003 - test double
            return {}

    settings = Settings(
        data_dir=tmp_path / "data",
        llm_primary="gemini",
        llm_fallback=["mock"],
        embedding_backend="hash",
    )
    monkeypatch.setattr(
        cli_module, "_build_stack", lambda args: (settings, FakeRepo(), FakeGraph(), None)
    )
    monkeypatch.chdir(tmp_path)
    argv = [
        "--dataset",
        str(ROOT / "data" / "eval" / "golden.jsonl"),
        "--limit",
        "1",
        "--provider",
        "gemini",
        "--fail-on-contamination",
        "--allow-unresolved",
        "--json",
        "--quiet",
    ]
    code = cli_module.main(argv)
    summary = json.loads(capsys.readouterr().out)
    assert code == 1
    assert summary["contaminated"] is True
    assert summary["provider_mix"] == {"mock": 1}
    assert "q001" in (summary["contamination_reason"] or "")
    assert summary["fail_on_contamination"] is True
    assert any(w.startswith("CONTAMINATED RUN") for w in summary["warnings"])

    # Default behaviour stays non-blocking: same report, no flag -> exit 0.
    assert cli_module.main(argv[:6] + ["--allow-unresolved", "--json", "--quiet"]) == 0


def test_parse_case_ids_validates_unknown_empty_and_duplicates(cli_module) -> None:
    cases = [SimpleNamespace(id="q001"), SimpleNamespace(id="q003")]
    assert cli_module.parse_case_ids("q001, q003", cases) == ["q001", "q003"]
    assert cli_module.parse_case_ids(None, cases) is None
    assert cli_module.parse_case_ids("q003,q003", cases) == ["q003"]
    for raw in ("", "  ", "q001,", "q999"):
        with pytest.raises(ValueError):
            cli_module.parse_case_ids(raw, cases)


def test_cli_rejects_unknown_and_empty_ids(cli_module, capsys: pytest.CaptureFixture) -> None:
    base = ["--dataset", str(ROOT / "data" / "eval" / "golden.jsonl"), "--limit", "1"]
    assert cli_module.main(base + ["--ids", "q999"]) == 2
    assert "unknown case id(s)" in capsys.readouterr().err
    assert cli_module.main(base + ["--ids", " "]) == 2
    assert "--ids requires" in capsys.readouterr().err


def _install_fake_stack(cli_module, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nexora.config import Settings
    from nexora.models import Citation, QueryResponse, ValidationResult

    response = QueryResponse(
        answer="Refunds are available within 30 days.",
        citations=[
            Citation(index=1, chunk_id="b", doc_id="doc1", filename="faq.txt", quote="30 days")
        ],
        confidence=0.8,
        abstained=False,
        validation=ValidationResult(passed=True, quote_match_ratio=1.0),
        trace_id="tr_subset",
    )

    class FakeGraph:
        async def answer(self, request):  # noqa: ANN001 - test double
            return response

    class FakeRepo:
        def get_trace(self, trace_id: str) -> dict:
            return {"graph_trace": {"retrieved_chunk_ids": ["b"]}}

        def save_eval_run(self, *args, **kwargs):  # noqa: ANN002, ANN003 - test double
            return {}

    settings = Settings(
        data_dir=tmp_path / "data",
        llm_primary="mock",
        llm_fallback=["mock"],
        embedding_backend="hash",
    )
    monkeypatch.setattr(
        cli_module, "_build_stack", lambda args: (settings, FakeRepo(), FakeGraph(), None)
    )
    monkeypatch.chdir(tmp_path)


def test_cli_ids_subset_and_composition(
    cli_module, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    dataset = str(ROOT / "data" / "eval" / "golden.jsonl")

    def run(extra: list[str]) -> list[str]:
        _install_fake_stack(cli_module, tmp_path, monkeypatch)
        code = cli_module.main(
            ["--dataset", dataset, *extra, "--allow-unresolved", "--json", "--quiet"]
        )
        assert code == 0
        summary = json.loads(capsys.readouterr().out)
        written = json.loads(Path(summary["report_path"]).read_text(encoding="utf-8"))
        return [row["id"] for row in written["per_item"]]

    assert run(["--ids", "q001,q003"]) == ["q001", "q003"]
    # ids ∩ difficulty, then limit (dataset order): q001/q002 are easy, q040/q041 hard.
    assert run(["--ids", "q001,q002,q040,q041", "--difficulty", "hard", "--limit", "1"]) == ["q040"]
