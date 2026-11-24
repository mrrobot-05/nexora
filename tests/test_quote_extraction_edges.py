"""Edge cases for quote extraction when the citation marker sits in a quote."""

from __future__ import annotations

import re

import pytest

from nexora.models import RetrievedChunk
from nexora.validation.citations import (
    extract_quote,
    parse_citations,
    quote_match_ratio,
    validate_answer,
)

_EVIDENCE = "Refunds are available within 30 calendar days of purchase"


def _marker_end(text: str) -> int:
    """End offset of the first numeric/list marker in *text*."""
    match = re.search(r"\[[\d,]+\]", text)
    assert match is not None
    return match.end()


@pytest.fixture
def passage() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="chunk-1",
        doc_id="doc-1",
        text=f"{_EVIDENCE}. Contact support@example.com for details.",
        score=0.9,
        filename="policy.pdf",
        page=3,
    )


# --- marker inside a quotation ------------------------------------------------


def test_marker_inside_straight_double_quotes() -> None:
    text = f'The document says "{_EVIDENCE} [1]" verbatim.'
    assert extract_quote(text, _marker_end(text)) == _EVIDENCE


def test_marker_inside_curly_double_quotes() -> None:
    text = f"The document says \u201c{_EVIDENCE} [1]\u201d verbatim."
    assert extract_quote(text, _marker_end(text)) == _EVIDENCE


def test_marker_inside_curly_single_quotes() -> None:
    text = f"The document says \u2018{_EVIDENCE} [1]\u2019 verbatim."
    assert extract_quote(text, _marker_end(text)) == _EVIDENCE


def test_marker_inside_straight_single_quotes() -> None:
    text = f"The document says '{_EVIDENCE} [1]' verbatim."
    assert extract_quote(text, _marker_end(text)) == _EVIDENCE


def test_marker_immediately_followed_by_closing_quote() -> None:
    text = f'The document says "{_EVIDENCE}[1]" verbatim.'
    assert extract_quote(text, _marker_end(text)) == _EVIDENCE


def test_duplicate_marker_inside_quote() -> None:
    text = f'The document says "{_EVIDENCE} [1][1]" verbatim.'
    assert extract_quote(text, _marker_end(text)) == _EVIDENCE


def test_index_list_marker_inside_quote() -> None:
    text = f'The document says "{_EVIDENCE} [1,2]" verbatim.'
    assert extract_quote(text, _marker_end(text)) == _EVIDENCE


def test_parse_citations_uses_enclosing_quote(passage: RetrievedChunk) -> None:
    draft = f'The document says "{_EVIDENCE} [1]" verbatim.'
    citations = parse_citations(draft, [passage]).citations
    assert len(citations) == 1
    assert citations[0].quote == _EVIDENCE
    assert quote_match_ratio(citations, [passage]) == 1.0


def test_end_to_end_validate_answer_passes_marker_inside_quote(
    passage: RetrievedChunk,
) -> None:
    draft = f'The document says "{_EVIDENCE} [1]" verbatim.'
    citations, result = validate_answer(draft, [passage])
    assert [citation.index for citation in citations] == [1]
    assert result.passed
    assert result.quote_match_ratio == 1.0
    assert result.reasons == []


# --- preserved and newly handled after-marker behaviour ----------------------


def test_normal_after_marker_case_unchanged() -> None:
    answer = "The policy says [1] refunds take 30 days. Next topic."
    assert extract_quote(answer, _marker_end(answer)) == "refunds take 30 days"


def test_before_marker_fallback_unchanged() -> None:
    answer = "Refunds take 30 days [1]. Support is available [2]."
    assert extract_quote(answer, answer.index("[1]") + 3) == "Refunds take 30 days"


def test_marker_followed_by_nothing_uses_before_fallback() -> None:
    answer = "Refunds take 30 days [1]"
    assert extract_quote(answer, _marker_end(answer)) == "Refunds take 30 days"


def test_marker_followed_by_list_marker_then_bullet() -> None:
    answer = "Refunds take 30 days [1] [1] * bullet text here."
    quote = extract_quote(answer, answer.index("[1]") + 3)
    assert quote == "* bullet text here"
    assert "[" not in quote


def test_sentence_boundary_trimming() -> None:
    answer = "The policy says [1] first sentence. Second sentence here."
    assert extract_quote(answer, _marker_end(answer)) == "first sentence"


def test_after_marker_skips_following_markers_and_dashes() -> None:
    answer = 'The claim [1] [2] \u2014 "verbatim evidence."'
    assert extract_quote(answer, answer.index("[1]") + 3) == "verbatim evidence"


def test_after_marker_skips_duplicate_then_quote() -> None:
    answer = 'The claim [1][1] "verbatim evidence."'
    assert extract_quote(answer, answer.index("[1]") + 3) == "verbatim evidence"


def test_apostrophe_before_marker_is_not_a_quote_delimiter() -> None:
    answer = "The company's policy [1] refunds take 30 days."
    assert extract_quote(answer, _marker_end(answer)) == "refunds take 30 days"


def test_enclosing_quote_respects_window() -> None:
    text = 'He said "' + ("word " * 100) + '[1]" done.'
    quote = extract_quote(text, _marker_end(text), window=600)
    assert len(quote) <= 600
    assert quote.startswith("word word word")
