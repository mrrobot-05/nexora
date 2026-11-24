"""RRF rank accounting when one leg contains duplicate ids."""

from __future__ import annotations

import pytest

from nexora.retrieval.hybrid import reciprocal_rank_fusion


def test_duplicate_within_leg_does_not_advance_later_ranks() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "a", "c"], ["b", "d", "b"]], 60)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    # Before the fix 'c' was ranked 4th (1/64) because of the duplicate 'a'.
    assert scores["c"] == pytest.approx(1 / 63)
    assert scores["d"] == pytest.approx(1 / 62)
    assert [chunk_id for chunk_id, _ in fused] == ["b", "a", "d", "c"]


def test_leg_entirely_duplicates_counts_once() -> None:
    assert reciprocal_rank_fusion([["x", "x", "x"], ["x", "x"]], 9) == [
        ("x", pytest.approx(2 / 10))
    ]


def test_duplicate_across_legs_still_sums_both_contributions() -> None:
    fused = reciprocal_rank_fusion([["a", "a"], ["a", "a"]], 9)
    assert fused == [("a", pytest.approx(2 / 10))]


def test_duplicate_across_legs_keeps_distinct_leg_ranks() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], 9)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 10 + 1 / 11)
    assert scores["b"] == pytest.approx(1 / 11 + 1 / 10)
    assert scores["a"] == pytest.approx(scores["b"])


def test_empty_legs() -> None:
    assert reciprocal_rank_fusion([[], []], 60) == []
    assert reciprocal_rank_fusion([], 60) == []
    assert reciprocal_rank_fusion([["a"], []], 60) == [("a", pytest.approx(1 / 61))]


def test_single_leg_ranks_unique_ids_from_one() -> None:
    fused = reciprocal_rank_fusion([["c", "a", "b"]], 9)
    assert fused == [
        ("c", pytest.approx(1 / 10)),
        ("a", pytest.approx(1 / 11)),
        ("b", pytest.approx(1 / 12)),
    ]


def test_rank_one_only_case() -> None:
    assert reciprocal_rank_fusion([["only"]], 0) == [("only", 1.0)]
    assert reciprocal_rank_fusion([["a", "b", "c"]], 60) == [
        ("a", pytest.approx(1 / 61)),
        ("b", pytest.approx(1 / 62)),
        ("c", pytest.approx(1 / 63)),
    ]


def test_deterministic_tie_break_and_negative_k() -> None:
    fused = reciprocal_rank_fusion([["b"], ["a"]], 60)
    assert [chunk_id for chunk_id, _ in fused] == ["a", "b"]
    assert fused[0][1] == pytest.approx(fused[1][1])
    with pytest.raises(ValueError, match="rrf_k must be >= 0"):
        reciprocal_rank_fusion([["a"]], -1)
