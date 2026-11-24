"""Orchestration tests for the model-free retrieval ablation CLI and report."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nexora.evaluation.ablation import AblationReport, RetrievalAblation
from nexora.evaluation.dataset import GoldenCase

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_ablation.py"

DENSE = {
    "qa": ["a", "b", "c"],
    "qb": ["x", "y"],
    "qc": ["a", "b", "c"],
}
SPARSE = {
    "qa": ["d", "b", "e"],  # b is rank 2 in both legs: RRF promotes it to first
    "qb": ["y", "x"],
    "qc": ["d", "b", "e"],  # no relevant chunk anywhere: recall@5 == 0
}


def _case(case_id: str, relevant: list[str], difficulty: str, tags: list[str]) -> GoldenCase:
    return GoldenCase.model_validate(
        {
            "id": case_id,
            "query": case_id,
            "relevant_chunk_ids": relevant,
            "relevant_doc_filenames": ["faq.txt"],
            "expected_answer": "answer",
            "must_cite_doc_ids": ["doc1"],
            "must_cite_filenames": ["faq.txt"],
            "expected_abstain": not relevant,
            "answerable": bool(relevant),
            "difficulty": difficulty,
            "tags": tags,
            "anchor": "answer",
            "notes": "test",
        }
    )


class FakeStore:
    """Dense leg with deterministic, query-keyed orderings."""

    embedder = SimpleNamespace(name="hash", dimension=384)

    def query(self, query: str, *, top_k: int, doc_ids: list[str] | None = None) -> list[Any]:
        return [
            (chunk_id, 0.9 - index * 0.1, "text")
            for index, chunk_id in enumerate(DENSE[query][:top_k])
        ]


class FakeBM25:
    """Sparse leg with deterministic, query-keyed orderings."""

    def search(self, query: str, *, top_k: int, doc_ids: list[str] | None = None) -> list[Any]:
        return [
            (chunk_id, float(10 - index)) for index, chunk_id in enumerate(SPARSE[query][:top_k])
        ]


class FakeRetriever:
    """Optional hydration/reranker hooks used only by the rerank configuration."""

    def __init__(self, *, reverse: bool = False) -> None:
        self.reranker = SimpleNamespace(
            name="fake",
            rerank=lambda query, chunks: list(reversed(chunks)) if reverse else list(chunks),
        )

    def _hydrate(self, ids: list[str], scores: dict[str, float]) -> list[Any]:
        return [SimpleNamespace(chunk_id=chunk_id, text=chunk_id) for chunk_id in ids]


def _settings(*, enable_rerank: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        rrf_k=60,
        final_top_k=6,
        chunk_size=800,
        chunk_overlap=120,
        embedding_backend="hash",
        enable_rerank=enable_rerank,
    )


def _ablation(*, enable_rerank: bool = False, reverse: bool = False) -> RetrievalAblation:
    return RetrievalAblation(
        FakeRetriever(reverse=reverse),
        FakeStore(),
        FakeBM25(),
        _settings(enable_rerank=enable_rerank),
        repo=None,
        dataset="golden.jsonl",
    )


def _cases() -> list[GoldenCase]:
    return [
        _case("qa", ["b"], "easy", ["billing"]),
        _case("qb", [], "hard", ["abstain"]),  # n_scored must exclude this one
        _case("qc", ["z"], "hard", ["security"]),  # recall@5 == 0 everywhere
    ]


def test_ablation_numbers_and_n_scored() -> None:
    report = _ablation().run(_cases(), k_values=(1, 3))
    assert report.cases == 3 and report.k_values == [1, 3]
    dense, hybrid = report.configurations["dense"], report.configurations["hybrid"]
    assert dense["1"]["recall@k"] == 0.0  # b is at rank 2 in the dense leg
    assert dense["3"]["recall@k"] == 0.5  # qa hit, qc miss, qb unscored
    assert dense["3"]["mrr"] == 0.25
    assert dense["3"]["n_scored"] == 2
    assert hybrid["1"]["recall@k"] == 0.5  # RRF promotes b to rank 1 for qa
    assert hybrid["1"]["mrr"] == 0.5
    assert hybrid["3"]["ndcg@k"] is not None
    assert set(report.failures["dense"]) == {"qc"}
    assert set(report.failures["hybrid"]) == {"qc"}
    assert report.failures["sparse"] == ["qc"]
    assert report.embedding_backend == "hash"
    assert (report.chunk_size, report.chunk_overlap, report.rrf_k, report.final_top_k) == (
        800,
        120,
        60,
        6,
    )


def test_ablation_skipped_rerank_has_reason_and_row() -> None:
    report = _ablation().run(_cases(), k_values=(1, 5))
    assert "hybrid+rerank" in report.skipped
    assert "disabled" in report.skipped["hybrid+rerank"]
    assert set(report.configurations["hybrid+rerank"]) == {"1", "5"}
    assert all(cell["recall@k"] is None for cell in report.configurations["hybrid+rerank"].values())
    assert "hybrid+rerank" not in report.failures
    assert report.timings_ms["hybrid+rerank"] == 0.0


def test_ablation_rerank_uses_existing_candidates() -> None:
    report = _ablation(enable_rerank=True, reverse=True).run(_cases(), k_values=(3,))
    assert report.skipped == {}
    assert report.per_case[0]["rankings"]["hybrid"][0] == "b"
    assert report.per_case[0]["rankings"]["hybrid+rerank"][0] == "e"
    # Reversal pushes the relevant chunk out of the top 3, changing the metric.
    assert report.configurations["hybrid+rerank"]["3"]["recall@k"] == 0.0
    assert report.timings_ms["hybrid+rerank"] > 0.0


def test_ablation_breakdowns_cover_every_case() -> None:
    report = _ablation().run(_cases(), k_values=(3,))
    for config in ("dense", "sparse", "hybrid"):
        assert (
            sum(entry["cases"]["cases"] for entry in report.per_difficulty[config].values())
            == report.cases
        )
        assert sum(entry["cases"]["cases"] for entry in report.per_tag[config].values()) == sum(
            len(case.tags) for case in _cases()
        )
        assert report.per_difficulty[config]["hard"]["cases"]["cases"] == 2
        assert report.per_difficulty[config]["easy"]["3"]["n_scored"] == 1


def test_ablation_report_json_round_trip() -> None:
    report = _ablation().run(_cases(), k_values=(1, 3))
    restored = AblationReport.model_validate_json(report.model_dump_json())
    assert restored == report
    assert json.loads(report.model_dump_json())["k_values"] == [1, 3]


def test_ablation_rejects_empty_k_values() -> None:
    with pytest.raises(Exception, match="k_values"):
        _ablation().run(_cases(), k_values=())


def test_run_ablation_cli_help() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    for flag in (
        "--dataset",
        "--limit",
        "--k",
        "--rerank",
        "--json",
        "--out",
        "--embedding-backend",
    ):
        assert flag in result.stdout
