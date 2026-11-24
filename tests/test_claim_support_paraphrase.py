"""Sentence-level claim support: faithful paraphrases, numbers and markers."""

from __future__ import annotations

from nexora.models import Citation, RetrievedChunk
from nexora.validation.citations import (
    claim_support,
    claim_support_detailed,
    extract_quote,
    validate_answer,
    verify_quote,
)

REFUND_CHUNK = (
    "Refunds are processed for customers within 30 business days of purchase. "
    "Contact support@example.com to start a refund request."
)
SUPPORT_CHUNK = "Support answers are provided within 24 hours on weekdays by the help desk."
PARAPHRASE = (
    "Refunds are processed for customers within thirty-ish business days of "
    "purchase additionally [1]."
)
CHANGED_NUMBER = (
    "Refunds are processed for customers within 90 business days of purchase additionally [1]."
)


def passages() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="chunk-1",
            doc_id="doc-1",
            text=REFUND_CHUNK,
            score=0.9,
            filename="refunds.md",
        ),
        RetrievedChunk(
            chunk_id="chunk-2",
            doc_id="doc-2",
            text=SUPPORT_CHUNK,
            score=0.9,
            filename="support.md",
        ),
    ]


def citation(index: int, sentence: str, chunk_id: str) -> Citation:
    quote = extract_quote(sentence, sentence.index(f"[{index}]") + len(f"[{index}]"))
    return Citation(
        index=index,
        chunk_id=chunk_id,
        doc_id="doc-1",
        filename="refunds.md",
        quote=quote,
    )


def test_faithful_paraphrase_with_marker_uses_containment() -> None:
    detail = claim_support_detailed(PARAPHRASE, [citation(1, PARAPHRASE, "chunk-1")], passages())
    assert detail.methods == ["containment"]
    assert detail.counts == {"exact": 0, "fuzzy": 0, "containment": 1, "none": 0}
    assert detail.ratio == 0.0 and detail.offending == []


def test_paraphrase_with_changed_number_is_unsupported() -> None:
    detail = claim_support_detailed(
        CHANGED_NUMBER, [citation(1, CHANGED_NUMBER, "chunk-1")], passages()
    )
    assert detail.methods == ["none"]
    assert detail.ratio == 1.0
    assert detail.offending == [CHANGED_NUMBER]


def test_sentence_without_marker_is_unsupported_even_if_words_appear() -> None:
    sentence = "Refunds are processed for customers within 30 business days of purchase."
    detail = claim_support_detailed(sentence, [], passages())
    assert detail.methods == ["none"]
    assert detail.ratio == 1.0


def test_marker_pointing_at_unrelated_chunk_is_unsupported() -> None:
    detail = claim_support_detailed(PARAPHRASE, [citation(1, PARAPHRASE, "chunk-2")], passages())
    assert detail.methods == ["none"]
    assert detail.ratio == 1.0


def test_multi_marker_supported_when_one_chunk_supports() -> None:
    sentence = (
        "Refunds are processed for customers within thirty-ish business days of "
        "purchase additionally [1,2]."
    )
    quote = "Refunds are processed for customers within thirty-ish business days of purchase additionally"
    citations = [
        Citation(index=1, chunk_id="chunk-2", doc_id="doc-2", filename="support.md", quote=quote),
        Citation(index=2, chunk_id="chunk-1", doc_id="doc-1", filename="refunds.md", quote=quote),
    ]
    detail = claim_support_detailed(sentence, citations, passages())
    assert detail.methods == ["containment"]


def test_short_sentence_without_quote_is_not_supported_by_containment() -> None:
    sentence = "Refunds take thirty days [1]."
    detail = claim_support_detailed(sentence, [citation(1, sentence, "chunk-1")], passages())
    assert detail.methods == ["none"]
    assert detail.ratio == 1.0


def test_end_to_end_validate_answer_now_passes_paraphrase() -> None:
    answer = (
        "Refunds are processed for customers within 30 business days of purchase [1]. "
        "Support answers are given within twenty-four hours on weekdays by help desk [2]."
    )
    # The second sentence's verbatim quote never verified, so the old
    # marker-only rule counted it unsupported (ratio 0.5 > 0.30 -> abstain).
    quote = extract_quote(answer, answer.index("[2]") + 3)
    assert not verify_quote(quote, SUPPORT_CHUNK).matched

    citations, result = validate_answer(answer, passages())
    assert result.passed
    assert result.quote_match_ratio == 0.5  # gate is equality-allowed
    assert result.unsupported_claim_ratio == 0.0
    assert result.reasons == []
    assert result.support_method_counts == {
        "exact": 1,
        "fuzzy": 0,
        "containment": 1,
        "none": 0,
    }
    assert [entry["method"] for entry in result.sentence_support] == [
        "exact",
        "containment",
    ]
    assert [citation.index for citation in citations] == [1, 2]

    # The compatibility wrapper reports the same enriched ratio.
    ratio, offending = claim_support(answer, citations, passages())
    assert (ratio, offending) == (0.0, [])
