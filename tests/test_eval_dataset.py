"""Tests for the golden JSONL loader, stats and filters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nexora.core.errors import EvaluationError
from nexora.evaluation.dataset import (
    GOLDEN_FIELDS,
    DatasetStats,
    GoldenCase,
    filter_cases,
    load_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data" / "eval" / "golden.jsonl"


@pytest.fixture(scope="module")
def cases() -> list[GoldenCase]:
    return load_dataset(GOLDEN)


def _write(tmp_path: Path, records: list[dict]) -> Path:
    path = tmp_path / "golden.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def _record(**overrides: object) -> dict:
    data: dict[str, object] = {
        "id": "q001",
        "query": "What is the refund window?",
        "relevant_chunk_ids": ["c0"],
        "relevant_doc_filenames": ["faq.txt"],
        "expected_answer": "30 days",
        "must_cite_doc_ids": ["doc1"],
        "must_cite_filenames": ["faq.txt"],
        "expected_abstain": False,
        "answerable": True,
        "difficulty": "easy",
        "tags": ["billing", "policy"],
        "anchor": "30 days",
        "notes": "test",
    }
    data.update(overrides)
    return data


def test_loads_real_48_case_golden_set(cases: list[GoldenCase]) -> None:
    assert len(cases) == 48
    assert [case.id for case in cases[:3]] == ["q001", "q002", "q003"]
    assert cases[0].query == "What is Nexora's refund window?"
    assert cases[0].relevant_chunk_ids == ["doc_sample_bf5135cb74ac8f7f::c0000"]
    assert cases[0].relevant_doc_filenames == ["pricing-faq.txt"]
    assert cases[0].tags == ["billing", "policy"]
    assert tuple(GoldenCase.model_fields) == GOLDEN_FIELDS


def test_golden_coverage_stats(cases: list[GoldenCase]) -> None:
    stats = DatasetStats.from_cases(cases)
    assert stats.cases == 48
    assert stats.by_difficulty == {"easy": 12, "medium": 14, "hard": 22}
    assert stats.by_doc == {
        "security-runbook.md": 15,
        "employee-handbook.pdf": 13,
        "nexora-product-spec.docx": 10,
        "pricing-faq.txt": 10,
        "api-reference.html": 7,
    }
    assert stats.abstain == 4 and stats.answerable == 44
    assert stats.by_tag["security"] == 19
    assert stats.chunk_refs == 61  # matches CORPUS.md's "Resolved chunk ids"
    assert stats.unique_chunk_ids == 23


def test_extra_keys_are_ignored(tmp_path: Path) -> None:
    path = _write(tmp_path, [_record(future_field={"x": 1})])
    loaded = load_dataset(path)
    assert loaded[0].id == "q001"
    assert "future_field" not in loaded[0].model_dump()


def test_duplicate_ids_rejected_with_both_line_numbers(tmp_path: Path) -> None:
    path = _write(tmp_path, [_record(), _record(id="q002"), _record()])
    with pytest.raises(EvaluationError) as excinfo:
        load_dataset(path)
    message = str(excinfo.value)
    assert "line 3" in message and "q001" in message and "line 1" in message
    assert excinfo.value.details["field"] == "id"


def test_missing_field_error_names_line_and_field(tmp_path: Path) -> None:
    record = _record()
    del record["query"]
    path = _write(tmp_path, [record])
    with pytest.raises(EvaluationError) as excinfo:
        load_dataset(path)
    message = str(excinfo.value)
    assert "line 1" in message and "query" in message and "field" in message


def test_invalid_json_error_names_line(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    path.write_text(json.dumps(_record()) + "\n{not json}\n", encoding="utf-8")
    with pytest.raises(EvaluationError, match="line 2"):
        load_dataset(path)


def test_missing_file_raises_evaluation_error(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="cannot read golden dataset"):
        load_dataset(tmp_path / "missing.jsonl")


def test_filter_cases_tags_are_or_and_order_is_preserved(cases: list[GoldenCase]) -> None:
    filtered = filter_cases(cases, tags=["abstain"])
    assert [case.id for case in filtered] == ["q040", "q041", "q042", "q043"]
    combined = filter_cases(cases, tags=["abstain", "hr"])
    assert combined[0].id == "q003"
    assert "q040" in {case.id for case in combined}
    assert len(combined) == len({case.id for case in combined})


def test_filter_cases_difficulty_ids_and_limit(cases: list[GoldenCase]) -> None:
    easy = filter_cases(cases, difficulties=["easy"])
    assert len(easy) == 12 and all(case.difficulty == "easy" for case in easy)
    selected = filter_cases(cases, ids=["q048", "q001"])
    assert [case.id for case in selected] == ["q001", "q048"]
    assert [case.id for case in filter_cases(cases, ids=["q001"], limit=5)] == ["q001"]
    assert filter_cases(cases, limit=0) == []
    assert filter_cases(cases, tags=["abstain"], difficulties=["easy"]) == []
