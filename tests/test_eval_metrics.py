"""Hand-checkable tests for the pure evaluation metrics.

Every expected value here is computed from the formulas in
``docs/ARCHITECTURE.md`` §9 and ``docs/EVALUATION.md``, not from the
implementation.  Example: ``retrieved=[a,b,c]``, ``relevant=[b,d]`` gives
recall@3 = 1/2, MRR = 1/2 and nDCG@3 = (1/log2 3) / (1 + 1/log2 3).
"""

from __future__ import annotations

import math

import pytest

from nexora.evaluation import metrics
from nexora.evaluation.dataset import GoldenCase
from nexora.models import Citation, QueryResponse, ValidationResult


def _case(**overrides: object) -> GoldenCase:
    data: dict[str, object] = {
        "id": "q001",
        "query": "What is the refund window?",
        "relevant_chunk_ids": ["b", "d"],
        "relevant_doc_filenames": ["faq.txt"],
        "expected_answer": "Refunds are available within 30 calendar days of purchase.",
        "must_cite_doc_ids": ["doc1"],
        "must_cite_filenames": ["faq.txt"],
        "expected_abstain": False,
        "answerable": True,
        "difficulty": "easy",
        "tags": ["billing"],
        "anchor": "within 30 calendar days",
        "notes": "test case",
    }
    data.update(overrides)
    return GoldenCase.model_validate(data)


def _response(
    answer: str,
    *,
    citations: list[Citation] | None = None,
    abstained: bool = False,
    ratio: float = 1.0,
) -> QueryResponse:
    return QueryResponse(
        answer=answer,
        citations=citations or [],
        confidence=0.7,
        abstained=abstained,
        validation=ValidationResult(passed=True, quote_match_ratio=ratio),
        trace_id="tr_test",
    )


# --- recall@k -------------------------------------------------------------


def test_recall_at_3_hand_computed() -> None:
    assert metrics.recall_at_k(["a", "b", "c"], ["b", "d"], 3) == 0.5


def test_recall_at_1_and_k_larger_than_list() -> None:
    assert metrics.recall_at_k(["a", "b", "c"], ["b", "d"], 1) == 0.0
    assert metrics.recall_at_k(["a", "b"], ["a", "b"], 99) == 1.0
    assert metrics.recall_at_k(["a", "b"], ["a", "b"], 0) == 0.0


def test_recall_empty_ground_truth_is_none_not_zero() -> None:
    assert metrics.recall_at_k(["a"], [], 5) is None
    assert metrics.recall_at_k([], [], 5) is None


def test_recall_deduplicates_relevant_but_not_retrieved_slots() -> None:
    assert metrics.recall_at_k(["a", "a", "b"], ["a", "a"], 3) == 1.0
    assert metrics.recall_at_k(["x", "a"], ["a"], 1) == 0.0


# --- MRR ------------------------------------------------------------------


def test_mrr_hand_computed() -> None:
    assert metrics.mrr(["a", "b", "c"], ["b", "d"]) == 0.5
    assert metrics.mrr(["a", "b", "c"], ["c"]) == 1 / 3
    assert metrics.mrr(["a", "b", "c"], ["z"]) == 0.0


def test_mrr_empty_ground_truth_is_none() -> None:
    assert metrics.mrr(["a"], []) is None


# --- nDCG@k ----------------------------------------------------------------


def test_ndcg_at_3_hand_computed() -> None:
    expected = (1 / math.log2(3)) / (1 / math.log2(2) + 1 / math.log2(3))
    value = metrics.ndcg_at_k(["a", "b", "c"], ["b", "d"], 3)
    assert value == pytest.approx(expected)


def test_ndcg_better_ranking_scores_higher() -> None:
    ideal = metrics.ndcg_at_k(["b", "a", "c"], ["b", "d"], 3)
    worse = metrics.ndcg_at_k(["a", "b", "c"], ["b", "d"], 3)
    assert ideal > worse
    assert metrics.ndcg_at_k(["b", "d", "c"], ["b", "d"], 3) == 1.0


def test_ndcg_empty_ground_truth_and_zero_depth() -> None:
    assert metrics.ndcg_at_k(["a"], [], 5) is None
    assert metrics.ndcg_at_k(["a"], ["a"], 0) == 0.0
    assert metrics.ndcg_at_k([], ["a"], 5) == 0.0


# --- citation metrics ------------------------------------------------------


def test_citation_precision_hand_computed() -> None:
    assert metrics.citation_precision(["x", "y", "z"], ["y"]) == pytest.approx(1 / 3)
    assert metrics.citation_precision(["y", "y"], ["y"]) == 1.0
    assert metrics.citation_precision(["x"], ["y"]) == 0.0


def test_citation_precision_without_citations_is_none() -> None:
    assert metrics.citation_precision([], ["y"]) is None
    assert metrics.citation_precision(None, ["y"]) is None


def test_citation_recall_hand_computed() -> None:
    value = metrics.citation_recall(["a.md", "b.md"], ["a.md", "c.md"])
    assert value == 0.5
    assert metrics.citation_recall(["a.md", "c.md"], ["a.md", "c.md"]) == 1.0


def test_citation_recall_without_requirements_is_none() -> None:
    assert metrics.citation_recall(["a.md"], []) is None


# --- faithfulness / answers ------------------------------------------------


def test_faithfulness_reads_and_clamps_ratio() -> None:
    assert metrics.faithfulness(ValidationResult(passed=True, quote_match_ratio=0.75)) == 0.75
    assert metrics.faithfulness({"quote_match_ratio": 2.0}) == 1.0
    assert metrics.faithfulness(None) == 0.0


def test_answer_similarity_identical_disjoint_stopword_only() -> None:
    text = "Refunds are available within 30 calendar days of purchase."
    assert metrics.answer_similarity(text, text) == 1.0
    assert metrics.answer_similarity("alpha beta", "gamma delta") == 0.0
    assert metrics.answer_similarity("the and of", "and the of") == 0.0
    assert metrics.answer_similarity("", "") == 0.0


def test_answer_similarity_is_lexical_proxy_and_symmetric() -> None:
    expected = "Refunds are available within 30 calendar days of purchase."
    actual = "Refunds are available within 30 calendar days of purchase [1]."
    assert metrics.answer_similarity(expected, actual) == pytest.approx(1.0)
    paraphrase = "You can get your money back within a 30 calendar day window."
    value = metrics.answer_similarity(expected, paraphrase)
    assert 0.0 < value < 1.0
    assert metrics.answer_similarity(paraphrase, expected) == value


def test_answer_contains_expected() -> None:
    expected = "400 days"
    assert metrics.answer_contains_expected(expected, "Exactly 400 days.")
    assert not metrics.answer_contains_expected(expected, "30 days")
    assert metrics.answer_contains_expected("Refunds within 30 days", "Refunds within 30 days [1].")


def test_abstention_correct() -> None:
    assert metrics.abstention_correct(False, False)
    assert metrics.abstention_correct(True, True)
    assert not metrics.abstention_correct(False, True)
    assert not metrics.abstention_correct(True, False)


# --- aggregate -------------------------------------------------------------


def _row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "recall@k": 1.0,
        "mrr": 0.5,
        "ndcg@k": 0.5,
        "citation_precision": 1.0,
        "citation_recall": 1.0,
        "faithfulness": 0.8,
        "answer_similarity": 0.4,
        "abstention_correct": True,
        "answer_contains_expected": True,
        "latency_ms": 10.0,
        "abstained": False,
        "error": None,
    }
    row.update(overrides)
    return row


def test_aggregate_hand_computed_mean_skips_none_and_counts_contributors() -> None:
    rows = [
        _row(),
        _row(
            **{
                "recall@k": None,
                "mrr": 1.0,
                "faithfulness": 0.4,
                "answer_similarity": 0.6,
                "abstention_correct": False,
                "abstained": True,
                "latency_ms": 20.0,
            }
        ),
        _row(
            **{
                "recall@k": 0.0,
                "mrr": None,
                "faithfulness": 0.0,
                "answer_similarity": 0.2,
                "abstention_correct": True,
                "error": "boom",
                "latency_ms": 30.0,
            }
        ),
    ]
    result = metrics.aggregate(rows)
    assert result["recall@k"] == 0.5  # (1.0 + 0.0) / 2, None skipped
    assert result["n_recall@k"] == 2
    assert result["mrr"] == 0.75  # (0.5 + 1.0) / 2, None skipped
    assert result["n_mrr"] == 2
    assert result["answer_similarity"] == 0.4  # (0.4 + 0.6 + 0.2) / 3
    assert result["n_answer_similarity"] == 3
    assert result["abstention_accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert result["cases"] == 3
    assert result["answered"] == 1
    assert result["abstained"] == 1
    assert result["errors"] == 1
    assert result["latency_p50_ms"] == 20.0
    assert result["latency_p95_ms"] == 30.0
    assert result["n_recall_at_k"] == 2 and result["n_ndcg_at_k"] == 3
    assert rows[0]["recall@k"] == 1.0  # aggregate does not mutate its input


def test_aggregate_empty_rows_returns_none_metrics_and_zero_counts() -> None:
    result = metrics.aggregate([])
    assert result["recall@k"] is None and result["n_recall@k"] == 0
    assert result["mrr"] is None and result["citation_precision"] is None
    assert result["cases"] == 0 and result["answered"] == 0
    assert result["latency_p50_ms"] == 0.0


def test_aggregate_includes_diagnostic_metrics_and_skips_none() -> None:
    rows = [
        _row(
            semantic_similarity=0.8,
            answer_containment=1.0,
            numeric_agreement=True,
        ),
        _row(
            semantic_similarity=None,
            answer_containment=0.5,
            numeric_agreement=None,
        ),
        _row(
            semantic_similarity=0.4,
            answer_containment=0.0,
            numeric_agreement=False,
        ),
    ]
    result = metrics.aggregate(rows)
    assert result["semantic_similarity"] == 0.6  # (0.8 + 0.4) / 2
    assert result["n_semantic_similarity"] == 2
    assert result["answer_containment"] == 0.5  # (1.0 + 0.5 + 0.0) / 3
    assert result["n_answer_containment"] == 3
    # Booleans are averaged like abstention_correct: True -> 1, False -> 0.
    assert result["numeric_agreement"] == 0.5
    assert result["n_numeric_agreement"] == 2
    empty = metrics.aggregate([])
    assert empty["semantic_similarity"] is None and empty["n_semantic_similarity"] == 0
    assert empty["answer_containment"] is None and empty["n_answer_containment"] == 0
    assert empty["numeric_agreement"] is None and empty["n_numeric_agreement"] == 0


# --- per_case_report -------------------------------------------------------


def test_per_case_report_includes_all_metrics_and_evidence() -> None:
    case = _case()
    citation = Citation(
        index=1, chunk_id="b", doc_id="doc1", filename="faq.txt", quote="within 30 calendar days"
    )
    response = _response(case.expected_answer, citations=[citation], ratio=1.0)
    row = metrics.per_case_report(
        case,
        {
            "response": response,
            "retrieved_chunk_ids": ["a", "b", "c"],
            "latency_ms": 12.34567,
            "error": None,
        },
    )
    assert row["id"] == "q001" and row["query"] == case.query
    assert row["recall@k"] == 0.5 and row["mrr"] == 0.5
    assert row["ndcg@k"] == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)), abs=1e-4)
    assert row["citation_precision"] == 1.0 and row["citation_recall"] == 1.0
    assert row["faithfulness"] == 1.0 and row["answer_similarity"] == 1.0
    assert row["abstention_correct"] is True and row["pass"] is True
    assert row["answer"] == case.expected_answer
    assert row["cited_chunk_ids"] == ["b"]
    assert row["retrieved_chunk_ids"] == ["a", "b", "c"]
    assert row["latency_ms"] == 12.3457
    assert row["retrieval_metrics_available"] is True


def test_per_case_report_degrades_honestly_without_retrieval_ids() -> None:
    case = _case()
    citation = Citation(index=1, chunk_id="b", doc_id="doc1", filename="faq.txt", quote="30 days")
    response = _response(case.expected_answer, citations=[citation])
    row = metrics.per_case_report(
        case,
        {"response": response, "retrieved_chunk_ids": None, "latency_ms": 1.0},
    )
    assert row["recall@k"] is None and row["mrr"] is None and row["ndcg@k"] is None
    assert row["retrieval_metrics_available"] is False
    assert row["answer_similarity"] == 1.0  # answer-level metrics still computed
    assert row["citation_recall"] == 1.0 and row["pass"] is True


def test_per_case_report_error_and_abstention_reasons() -> None:
    case = _case()
    error_row = metrics.per_case_report(
        case,
        {
            "response": None,
            "retrieved_chunk_ids": [],
            "latency_ms": 1.0,
            "error": "RuntimeError: boom",
        },
    )
    assert error_row["pass"] is False and "boom" in error_row["reason"]
    assert error_row["recall@k"] == 0.0
    assert error_row["abstention_correct"] is None
    abstain_row = metrics.per_case_report(
        case, {"response": _response("I don't know", abstained=True), "latency_ms": 1.0}
    )
    assert abstain_row["pass"] is False
    assert "abstention" in abstain_row["reason"]
    expected_abstain = _case(expected_abstain=True, answerable=False)
    good = metrics.per_case_report(
        expected_abstain,
        {
            "response": _response("I don't have enough reliable evidence", abstained=True),
            "latency_ms": 1.0,
        },
    )
    assert good["pass"] is True and good["abstention_correct"] is True
