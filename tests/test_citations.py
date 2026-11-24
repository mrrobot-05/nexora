"""Tests for citation parsing, quote grounding and claim classification."""

from __future__ import annotations

import pytest

from nexora.models import RetrievedChunk
from nexora.validation.citations import (
    ABSTENTION_MESSAGE,
    claim_support,
    extract_quote,
    normalize_ws,
    parse_citations,
    parse_markers,
    quote_match_ratio,
    split_sentences,
    validate_answer,
    verify_quote,
)
from nexora.validation.policy import AbstentionInputs, confidence_score, should_abstain


@pytest.fixture
def passages() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="chunk-1",
            doc_id="doc-1",
            text=(
                "Refunds are processed within 30 business days. "
                "Contact support@example.com to start a refund request."
            ),
            score=0.91,
            filename="policy.pdf",
            page=3,
            section="Refunds",
        ),
        RetrievedChunk(
            chunk_id="chunk-2",
            doc_id="doc-2",
            text="Support answers are provided within 24 hours on weekdays.",
            score=0.82,
            filename="support.txt",
        ),
    ]


def test_normalize_ws_nfkc_and_collapse() -> None:
    assert normalize_ws("  Ｒｅｆｕｎｄｓ\t\n are  processed.  ") == "Refunds are processed."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("See [1].", [1]),
        ("See [1,2].", [1, 2]),
        ("See [1][2].", [1, 2]),
        ("[citation needed]", []),
        ("[link](https://example.com)", []),
    ],
)
def test_parse_markers_forms(text: str, expected: list[int]) -> None:
    assert [marker.index for marker in parse_markers(text)] == expected


def test_parse_markers_spans_point_at_bracket() -> None:
    markers = parse_markers("abc [1] def")
    assert markers[0].span == (4, 7)


def test_parse_markers_emits_invalid_indices_for_resolution() -> None:
    assert [marker.index for marker in parse_markers("[0] and [99]")] == [0, 99]


def test_parse_citations_maps_provenance(passages: list[RetrievedChunk]) -> None:
    result = parse_citations("Refunds are processed within 30 days [1].", passages)
    assert len(result.citations) == 1
    citation = result.citations[0]
    assert (citation.index, citation.chunk_id, citation.doc_id) == (1, "chunk-1", "doc-1")
    assert (citation.filename, citation.page) == ("policy.pdf", 3)
    assert result.problems == []
    assert result.marker_count == 1
    assert result.distinct_indices == 1


def test_parse_citations_deduplicates_and_sorts(passages: list[RetrievedChunk]) -> None:
    result = parse_citations("[2] then [1] and [1] again.", passages)
    assert [citation.index for citation in result.citations] == [1, 2]
    assert result.marker_count == 3
    assert result.distinct_indices == 2


def test_parse_citations_drops_unresolvable_indices(
    passages: list[RetrievedChunk],
) -> None:
    result = parse_citations("[0] [99] [1]", passages)
    assert [citation.index for citation in result.citations] == [1]
    assert len(result.problems) == 2
    assert "0" in result.problems[0] and "99" in result.problems[1]


def test_extract_quote_after_marker() -> None:
    answer = "The policy says [1] refunds take 30 days. Next topic."
    assert extract_quote(answer, answer.index("[1]") + 3) == "refunds take 30 days"


def test_extract_quote_falls_back_before_sentence_final_marker() -> None:
    answer = "Refunds take 30 days [1]. Support is available [2]."
    end = answer.index("[1]") + 3
    assert extract_quote(answer, end) == "Refunds take 30 days"


def test_extract_quote_respects_window() -> None:
    answer = "Fact " + "x " * 200 + "[1]"
    quote = extract_quote(answer, len(answer), window=40)
    assert len(quote) <= 40


def test_verify_quote_exact_ignores_case_and_whitespace() -> None:
    match = verify_quote("  REFUNDS   are processed\nwithin 30 business days.  ", "x refunds are processed within 30 business days. y")
    assert match.matched and match.method == "exact" and match.score == 1.0


def test_verify_quote_fuzzy_token_containment() -> None:
    quote = "The refund policy covers damaged goods and shipping delays."
    chunk = "Our refund policy covers damaged goods, shipping delays and more."
    match = verify_quote(quote, chunk)
    assert match.matched and match.method == "fuzzy" and match.score >= 0.8


def test_verify_quote_rejects_unrelated_text() -> None:
    match = verify_quote("The warranty lasts twelve months worldwide.", "Refunds take thirty days.")
    assert not match.matched and match.method == "none" and match.score < 0.8


def test_verify_quote_short_quote_requires_exact_match() -> None:
    quote = "damaged goods"
    assert verify_quote(quote, "We cover damaged goods and shipping delays.").matched
    assert not verify_quote(quote, "We cover broken goods and shipping delays.").matched


def test_quote_match_ratio_checks_own_chunk_only(passages: list[RetrievedChunk]) -> None:
    answer = "Support answers are provided within 24 hours on weekdays [1]."
    citations = parse_citations(answer, passages).citations
    assert quote_match_ratio(citations, passages) == 0.0
    assert quote_match_ratio([], passages) == 0.0


def test_quote_match_ratio_full_credit(passages: list[RetrievedChunk]) -> None:
    answer = "Refunds are processed within 30 business days [1]."
    citations = parse_citations(answer, passages).citations
    assert quote_match_ratio(citations, passages) == 1.0


def test_split_sentences_handles_abbreviations_and_decimals() -> None:
    text = "Dr. Smith met Acme Inc. at 3.5 pm. E.g. this works. I.e. that works too."
    assert split_sentences(text) == [
        "Dr. Smith met Acme Inc. at 3.5 pm.",
        "E.g. this works.",
        "I.e. that works too.",
    ]


def test_claim_support_flags_unsupported_sentence(
    passages: list[RetrievedChunk],
) -> None:
    answer = (
        "Refunds are processed within 30 business days [1]. "
        "The company is headquartered on Mars."
    )
    citations = parse_citations(answer, passages).citations
    ratio, offending = claim_support(answer, citations, passages)
    assert ratio == 0.5
    assert offending == ["The company is headquartered on Mars."]


def test_claim_support_excludes_pure_framing(passages: list[RetrievedChunk]) -> None:
    answer = (
        "Based on the provided documents, refunds are processed within 30 business days [1]. "
        "The sky is purple."
    )
    citations = parse_citations(answer, passages).citations
    ratio, offending = claim_support(answer, citations, passages)
    assert ratio == 1.0 and offending == ["The sky is purple."]


def test_validate_answer_passes_grounded_answer(passages: list[RetrievedChunk]) -> None:
    answer = (
        "Refunds are processed within 30 business days [1]. "
        "Support answers are provided within 24 hours on weekdays [2]."
    )
    citations, result = validate_answer(answer, passages)
    assert result.passed
    assert result.citation_parse_ok
    assert result.quote_match_ratio == 1.0
    assert result.unsupported_claim_ratio == 0.0
    assert result.reasons == []
    assert [citation.index for citation in citations] == [1, 2]


def test_validate_answer_fails_on_bad_quote_and_unsupported(
    passages: list[RetrievedChunk],
) -> None:
    answer = "The warranty lasts twelve months [1]. Mars has two moons."
    _, result = validate_answer(answer, passages)
    assert not result.passed
    assert result.citation_parse_ok  # parsing succeeded; the quote did not verify
    assert result.quote_match_ratio == 0.0
    assert result.unsupported_claim_ratio == 1.0
    assert any("could not be verified" in reason for reason in result.reasons)


def test_validate_answer_fails_on_unresolvable_marker(
    passages: list[RetrievedChunk],
) -> None:
    _, result = validate_answer("Refunds are processed within 30 days [9].", passages)
    assert not result.passed
    assert not result.citation_parse_ok
    assert any("could not be resolved" in reason for reason in result.reasons)


def test_validate_answer_fails_on_injection(passages: list[RetrievedChunk]) -> None:
    answer = "Refunds are processed within 30 business days [1]."
    _, result = validate_answer(answer, passages, injection_detected=True)
    assert not result.passed and result.injection_detected
    assert any("injection" in reason for reason in result.reasons)


def test_abstention_message_exact_text() -> None:
    assert ABSTENTION_MESSAGE == (
        "I don't have enough reliable evidence in the provided documents to answer that."
    )


@pytest.mark.parametrize(
    ("overrides", "expected_reason"),
    [
        ({"retrieved": []}, "no retrieved chunks"),
        ({"relevance_scores": {"a": 0.01, "b": 0.1}}, "below the 0.15 floor"),
        ({"quote_match_ratio": 0.4}, "quote match ratio"),
        ({"unresolvable_citation": True}, "could not be resolved"),
        ({"unsupported_claim_ratio": 0.5}, "unsupported claim ratio"),
        ({"injection_detected": True}, "injection"),
        ({"error": "provider down"}, "no draft answer"),
    ],
)
def test_should_abstain_rules(overrides: dict, expected_reason: str) -> None:
    inputs = AbstentionInputs(**{"retrieved": [object()], **overrides})
    abstain, reasons = should_abstain(inputs)
    assert abstain and any(expected_reason in reason for reason in reasons)


def test_should_abstain_allows_clean_grounded_state() -> None:
    inputs = AbstentionInputs(
        retrieved=[object()],
        relevance_scores={"a": 0.9},
        quote_match_ratio=1.0,
        unsupported_claim_ratio=0.0,
    )
    assert should_abstain(inputs) == (False, [])


def test_confidence_score_is_monotonic_in_every_component() -> None:
    base = confidence_score({"a": 0.5}, 0.8, ["a"], ["a"], 0.1)[0]
    assert confidence_score({"a": 0.9}, 0.8, ["a"], ["a"], 0.1)[0] > base
    assert confidence_score({"a": 0.5}, 1.0, ["a"], ["a"], 0.1)[0] > base
    less_cited = confidence_score({"a": 0.5}, 0.8, [], ["a", "b"], 0.1)[0]
    more_cited = confidence_score({"a": 0.5}, 0.8, ["a"], ["a", "b"], 0.1)[0]
    assert more_cited > less_cited
    assert confidence_score({"a": 0.5}, 0.8, ["a"], ["a"], 0.0)[0] > base


def test_confidence_score_is_capped_and_reports_components() -> None:
    score, components = confidence_score(
        {"a": 1.0, "b": 1.0}, 1.0, ["a", "b"], ["a", "b"], 0.0
    )
    assert score == pytest.approx(0.95)
    assert score <= 0.95
    assert set(components) == {
        "relevance", "quote_match", "citation_coverage", "claim_support"
    }
    assert all(0.0 <= value <= 1.0 for value in components.values())
