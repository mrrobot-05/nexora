"""Offline tests for scripts/merge_eval.py: compatibility, eligibility, provenance."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from nexora.evaluation import answer_source_fingerprint, metrics

ROOT = Path(__file__).resolve().parents[1]
MERGE = ROOT / "scripts" / "merge_eval.py"


@pytest.fixture(scope="module")
def merge_module():
    name = "_nexora_merge_eval_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, MERGE)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        pytest.fail(f"cannot import {MERGE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _golden(tmp_path: Path, ids: list[str] = ("q001", "q002", "q003")) -> Path:
    path = tmp_path / "golden.jsonl"
    lines = []
    for case_id in ids:
        lines.append(
            json.dumps(
                {
                    "id": case_id,
                    "query": f"question {case_id}",
                    "relevant_chunk_ids": ["a::c0000"],
                    "relevant_doc_filenames": ["faq.txt"],
                    "expected_answer": "30 days",
                    "must_cite_doc_ids": ["doc1"],
                    "must_cite_filenames": ["faq.txt"],
                    "expected_abstain": False,
                    "answerable": True,
                    "difficulty": "easy",
                    "tags": [],
                    "anchor": "30 days",
                    "notes": "test",
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _row(
    case_id: str, *, provider: str = "gemini", degraded: bool = False, answer: str = "30 days"
) -> dict[str, Any]:
    return {
        "id": case_id,
        "query": f"question {case_id}",
        "answer": answer,
        "provider": provider,
        "degraded": degraded,
        "abstained": False,
        "error": None,
        "latency_ms": 1.0,
        "answer_similarity": 1.0,
        "faithfulness": 1.0,
        "citation_recall": 1.0,
        "abstention_correct": True,
        "retrieved_chunk_ids": ["a::c0000"],
        "cited_chunk_ids": ["a::c0000"],
        "difficulty": "easy",
    }


def _report(
    tmp_path: Path,
    name: str,
    *,
    rows: list[dict[str, Any]],
    dataset: Path,
    model: str = "gemini-3.1-flash-lite",
    started_at: str = "2026-11-26T00:00:00+00:00",
    code_rev: str | None = None,
) -> Path:
    config: dict[str, Any] = {
        "llm_primary": "gemini",
        "requested_provider": "gemini",
        "gemini_model": model,
        "embedding_backend": "hash",
        "concurrency": 1,
        "answer_source_fingerprint": answer_source_fingerprint(ROOT / "src"),
    }
    if code_rev:
        config["code_rev"] = code_rev
    report = {
        "run_id": name,
        "name": name,
        "dataset": str(dataset),
        "cases": len(rows),
        "started_at": started_at,
        "duration_ms": 1234.0,
        "metrics": metrics.aggregate(rows),
        "per_item": rows,
        "config": config,
        "contaminated": False,
        "provider_mix": {},
    }
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return path


def _args(golden: Path, reports: list[Path], output: Path, *extra: str) -> list[str]:
    return [
        *[str(path) for path in reports],
        "--dataset",
        str(golden),
        "--expect-provider",
        "gemini",
        "--expect-model",
        "gemini-3.1-flash-lite",
        "--expect-code-rev",
        "abc123",
        "--output",
        str(output),
        *extra,
    ]


def test_merge_refuses_mismatched_model(
    merge_module, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    golden = _golden(tmp_path)
    a = _report(tmp_path, "a", rows=[_row("q001")], dataset=golden)
    b = _report(tmp_path, "b", rows=[_row("q002")], dataset=golden, model="gemini-2.0-flash")
    code = merge_module.main(_args(golden, [a, b], tmp_path / "out.json"))
    assert code == 2
    assert "model mismatch" in capsys.readouterr().err


def test_merge_refuses_fingerprint_mismatch(
    merge_module, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    golden = _golden(tmp_path)
    a = _report(tmp_path, "a", rows=[_row("q001")], dataset=golden)
    data = json.loads(a.read_text(encoding="utf-8"))
    data["config"]["answer_source_fingerprint"] = "0" * 64
    a.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert merge_module.main(_args(golden, [a], tmp_path / "out.json")) == 2
    assert "answer_source_fingerprint mismatch" in capsys.readouterr().err


def test_git_revision_is_informational(merge_module, tmp_path: Path) -> None:
    golden = _golden(tmp_path)
    a = _report(tmp_path, "a", rows=[_row("q001")], dataset=golden, code_rev="rev-a")
    b = _report(tmp_path, "b", rows=[_row("q002")], dataset=golden, code_rev="rev-b")
    output = tmp_path / "out.json"
    assert merge_module.main(_args(golden, [a, b], output, "--allow-missing")) == 0
    assert (
        json.loads(output.read_text(encoding="utf-8"))["config"]["code_rev_informational"]
        == "abc123"
    )


def test_merge_discards_mock_and_degraded_rows(merge_module, tmp_path: Path) -> None:
    golden = _golden(tmp_path)
    a = _report(
        tmp_path,
        "a",
        rows=[
            _row("q001"),
            _row("q002", provider="mock"),
            _row("q003", degraded=True),
        ],
        dataset=golden,
    )
    output = tmp_path / "out.json"
    assert merge_module.main(_args(golden, [a], output, "--allow-missing")) == 0
    merged = json.loads(output.read_text(encoding="utf-8"))
    assert [row["id"] for row in merged["per_item"]] == ["q001"]
    assert merged["provider_mix"] == {"gemini": 1}
    assert merged["contaminated"] is False
    assert set(merged["missing_ids"]) == {"q002", "q003"}


def test_merge_newest_wins_and_provenance(merge_module, tmp_path: Path) -> None:
    golden = _golden(tmp_path)
    old = _report(
        tmp_path,
        "old",
        rows=[_row("q001", answer="old")],
        dataset=golden,
        started_at="2026-11-26T00:00:00+00:00",
    )
    new = _report(
        tmp_path,
        "new",
        rows=[_row("q001", answer="new")],
        dataset=golden,
        started_at="2026-11-26T01:00:00+00:00",
    )
    output = tmp_path / "out.json"
    assert merge_module.main(_args(golden, [old, new], output, "--allow-missing")) == 0
    merged = json.loads(output.read_text(encoding="utf-8"))
    assert merged["per_item"][0]["answer"] == "new"
    provenance = {entry["file"]: entry["ids_contributed"] for entry in merged["merged_from"]}
    assert provenance[str(old)] == []
    assert provenance[str(new)] == ["q001"]


def test_merge_missing_ids_nonzero_and_honest_when_allowed(
    merge_module, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    golden = _golden(tmp_path)
    a = _report(tmp_path, "a", rows=[_row("q001")], dataset=golden)
    assert merge_module.main(_args(golden, [a], tmp_path / "out.json")) == 2
    assert "q002" in capsys.readouterr().err
    output = tmp_path / "allowed.json"
    assert merge_module.main(_args(golden, [a], output, "--allow-missing")) == 0
    merged = json.loads(output.read_text(encoding="utf-8"))
    assert merged["cases"] == 1 and merged["n_cases"] == 1
    assert set(merged["missing_ids"]) == {"q002", "q003"}


def test_merge_aggregate_equals_direct_aggregate(merge_module, tmp_path: Path) -> None:
    golden = _golden(tmp_path)
    a = _report(tmp_path, "a", rows=[_row("q001"), _row("q002")], dataset=golden)
    output = tmp_path / "out.json"
    assert merge_module.main(_args(golden, [a], output, "--allow-missing")) == 0
    merged = json.loads(output.read_text(encoding="utf-8"))
    assert merged["metrics"] == metrics.aggregate(merged["per_item"])
    assert merged["n_sessions"] == 1
