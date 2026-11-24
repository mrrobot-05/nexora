"""Tests for the diagnostic semantic/containment/numeric answer metrics.

All embedding tests use deterministic fakes — no model download, no network.
The runner integration tests use a fake graph and check that a broken embedder
is reported as ``None`` instead of aborting the evaluation.
"""

from __future__ import annotations

from typing import Any

import pytest

from nexora.config import Settings
from nexora.evaluation import metrics
from nexora.evaluation.dataset import GoldenCase
from nexora.evaluation.runner import EvaluationRunner
from nexora.models import QueryResponse, ValidationResult


class FixedEmbedder:
    """Embedder protocol fake with a fixed vector per text."""

    name = "fixed-fake"

    def __init__(self, vectors: dict[str, list[float]], *, raises: bool = False) -> None:
        self.vectors = vectors
        self.raises = raises
        self.calls: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        if self.raises:
            raise RuntimeError("embedder unavailable")
        return self.vectors[text]


def _case() -> GoldenCase:
    return GoldenCase.model_validate(
        {
            "id": "q001",
            "query": "What is the retention window?",
            "relevant_chunk_ids": ["b"],
            "relevant_doc_filenames": ["faq.txt"],
            "expected_answer": "400 days.",
            "must_cite_doc_ids": ["doc1"],
            "must_cite_filenames": ["faq.txt"],
            "expected_abstain": False,
            "answerable": True,
            "difficulty": "easy",
            "tags": ["policy"],
            "anchor": "400 days",
            "notes": "test",
        }
    )


class FakeRepo:
    def get_trace(self, trace_id: str) -> dict[str, Any]:
        raise KeyError(trace_id)

    def save_eval_run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"run_id": args[0]}


class FakeGraph:
    def __init__(self, answer: str) -> None:
        self.canned_answer = answer
        self.nodes = None

    async def answer(self, request: Any) -> QueryResponse:
        return QueryResponse(
            answer=self.canned_answer,
            citations=[],
            confidence=0.9,
            abstained=False,
            validation=ValidationResult(passed=True, quote_match_ratio=1.0),
            trace_id="tr_fake",
        )


# --- semantic_answer_similarity -------------------------------------------


def test_semantic_similarity_identical_orthogonal_and_negative() -> None:
    embedder = FixedEmbedder({"a": [1.0, 0.0], "b": [0.0, 1.0], "negative": [-1.0, 0.0]})
    assert metrics.semantic_answer_similarity("a", "a", embedder) == 1.0
    assert metrics.semantic_answer_similarity("a", "b", embedder) == 0.0
    # Negative cosine is clamped to 0.0, never reported as a negative score.
    assert metrics.semantic_answer_similarity("a", "negative", embedder) == 0.0


def test_semantic_similarity_none_empty_and_broken_embedder() -> None:
    embedder = FixedEmbedder({"a": [1.0, 0.0]})
    assert metrics.semantic_answer_similarity(None, "a", embedder) is None  # type: ignore[arg-type]
    assert metrics.semantic_answer_similarity("a", "", embedder) is None
    assert metrics.semantic_answer_similarity("   ", "a", embedder) is None
    assert metrics.semantic_answer_similarity("a", "a", None) is None
    assert metrics.semantic_answer_similarity("a", "a", object()) is None
    assert metrics.semantic_answer_similarity("a", "b", embedder) is None  # key missing
    broken = FixedEmbedder({"a": [1.0, 0.0]}, raises=True)
    assert metrics.semantic_answer_similarity("a", "a", broken) is None


def test_semantic_batch_matches_scalar_and_caches_repeats() -> None:
    embedder = FixedEmbedder({"a": [1.0, 0.0], "b": [0.0, 1.0]})
    pairs = [("a", "a"), ("a", "b"), ("b", "b"), (None, "a"), ("a", "missing")]
    batch = metrics.semantic_answer_similarity_batch(pairs, embedder)
    batch_calls = list(embedder.calls)
    scalar = [metrics.semantic_answer_similarity(x, y, embedder) for x, y in pairs]
    assert batch == scalar
    # Each distinct text is attempted once, even when reused across pairs.
    assert batch_calls.count("a") == 1 and batch_calls.count("b") == 1


# --- answer_containment ----------------------------------------------------


def test_answer_containment_sentence_present_scores_one() -> None:
    expected = "Refunds are available within 30 calendar days of purchase."
    actual = f"Policy note: {expected} [1] — see the FAQ for details."
    assert metrics.answer_containment(expected, actual) == 1.0
    assert metrics.answer_containment(expected, "30 days") < 1.0
    assert metrics.answer_containment("the and of", "anything") == 0.0


def test_answer_containment_beats_lexical_f1_for_verbose_correct_answer() -> None:
    # Concrete q032-style failure from docs/RESULTS_LLM.md: the answer states
    # the right number twice and adds six citation markers.
    expected = "400 days."
    actual = (
        "The Nexora data retention window is 400 days [1,2,3,4,5,6]. "
        "This window applies to every Nexora plan [1,3,4,5,6]."
    )
    f1 = metrics.answer_similarity(expected, actual)
    containment = metrics.answer_containment(expected, actual)
    assert f1 == pytest.approx(0.2762, abs=1e-4)  # lexical gate is 0.50
    assert containment == 1.0
    assert containment > 3 * f1


# --- numeric_agreement -----------------------------------------------------


def test_numeric_agreement_matching_conflicting_and_absent() -> None:
    expected = "Refunds are available within 30 calendar days of purchase."
    assert (
        metrics.numeric_agreement(expected, "Nexora allows refunds within 30 calendar days [1].")
        is True
    )
    assert metrics.numeric_agreement(expected, "The refund window is 90 calendar days.") is False
    assert metrics.numeric_agreement("No numbers in this expectation", "90 days") is None


def test_numeric_agreement_units_and_dates() -> None:
    # Different units are not a contradiction; extra numbers with a different
    # unit are ignored by this sanity check.
    assert (
        metrics.numeric_agreement(
            "Standard includes 50 GB of storage.",
            "The Standard plan includes 50 GB of storage and 400 days of logs.",
        )
        is True
    )
    assert metrics.numeric_agreement("Refund issued on June 5", "Refund issued on June 6") is False
    assert metrics.numeric_agreement("Refund issued on June 5", "Refund issued on 5 June") is True


# --- runner integration ----------------------------------------------------


def _runner(tmp_path: Any, embedder: Any, graph: FakeGraph) -> EvaluationRunner:
    return EvaluationRunner(
        graph,
        FakeRepo(),
        Settings(data_dir=tmp_path / "data", llm_primary="mock", llm_fallback=["mock"]),
        reports_dir=tmp_path / "reports",
        embedder=embedder,
    )


@pytest.mark.asyncio
async def test_runner_reports_semantic_similarity_with_n(tmp_path: Any) -> None:
    case = _case()
    answer = "The retention window is 400 days [1]."
    embedder = FixedEmbedder({case.expected_answer: [1.0, 0.0], answer: [0.9, 0.1]})
    report = await _runner(tmp_path, embedder, FakeGraph(answer)).run([case])
    expected_value = metrics.semantic_answer_similarity(case.expected_answer, answer, embedder)
    assert report.metrics["semantic_similarity"] == pytest.approx(expected_value, abs=1e-4)
    assert report.metrics["n_semantic_similarity"] == 1
    assert report.per_item[0]["semantic_similarity"] == pytest.approx(expected_value, abs=1e-4)
    assert report.config["semantic_metrics_available"] is True


@pytest.mark.asyncio
async def test_runner_degrades_when_embedder_raises(tmp_path: Any) -> None:
    case = _case()
    answer = "The retention window is 400 days [1]."
    embedder = FixedEmbedder({}, raises=True)
    report = await _runner(tmp_path, embedder, FakeGraph(answer)).run([case])
    assert report.metrics["semantic_similarity"] is None
    assert report.metrics["n_semantic_similarity"] == 0
    assert report.per_item[0]["semantic_similarity"] is None
    assert report.metrics["n_answer_similarity"] == 1  # other metrics still computed
    assert len(report.per_item) == 1


@pytest.mark.asyncio
async def test_runner_reuses_graph_embedder_without_a_second_instance(tmp_path: Any) -> None:
    case = _case()
    answer = "The retention window is 400 days [1]."
    embedder = FixedEmbedder({case.expected_answer: [1.0, 0.0], answer: [1.0, 0.0]})
    graph = FakeGraph(answer)
    graph.nodes = type("Nodes", (), {"retriever": type("R", (), {"embedder": embedder})()})()
    runner = EvaluationRunner(
        graph,
        FakeRepo(),
        Settings(data_dir=tmp_path / "data", llm_primary="mock", llm_fallback=["mock"]),
        reports_dir=tmp_path / "reports",
    )
    report = await runner.run([case])
    assert runner.embedder is embedder
    assert report.metrics["semantic_similarity"] == 1.0
    assert report.metrics["n_semantic_similarity"] == 1
