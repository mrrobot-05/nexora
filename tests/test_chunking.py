"""Tests for deterministic, structure-aware chunking invariants."""

from __future__ import annotations

import re

import pytest

from nexora.ingestion.chunking import chunk_document, count_tokens
from nexora.models import LoadedDocument, PageContent

_CHUNK_ID = re.compile(r"^doc-1::c\d{4}$")


def _doc(*pages: PageContent) -> LoadedDocument:
    return LoadedDocument(filename="doc.txt", mime="text/plain", pages=list(pages))


def _nonspace(text: str) -> str:
    return "".join(text.split())


def _is_subsequence(needle: str, haystack: str) -> bool:
    """True when every character of needle occurs in haystack in order."""

    iterator = iter(haystack)
    return all(any(char == wanted for char in iterator) for wanted in needle)


def test_chunk_ids_indices_and_token_counts_are_deterministic() -> None:
    doc = _doc(
        PageContent(
            page=1,
            text="Alpha policy. " * 20 + "\n\n" + "Beta policy. " * 20,
            section="Intro",
        )
    )
    first = chunk_document(doc, chunk_size=40, chunk_overlap=8, doc_id="doc-1")
    second = chunk_document(doc, chunk_size=40, chunk_overlap=8, doc_id="doc-1")
    assert first == second
    assert len(first) > 1
    for index, chunk in enumerate(first):
        assert _CHUNK_ID.match(chunk.chunk_id)
        assert chunk.chunk_index == index
        assert chunk.doc_id == "doc-1"
        assert chunk.token_count == count_tokens(chunk.text)
        assert chunk.text.strip()


def test_pages_are_hard_boundaries_and_sections_are_preserved() -> None:
    doc = _doc(
        PageContent(page=1, text="First page content. " * 10, section="Returns"),
        PageContent(page=2, text="Second page content. " * 10, section="Warranty"),
    )
    chunks = chunk_document(doc, chunk_size=20, chunk_overlap=5, doc_id="doc-1")
    assert chunks
    assert {chunk.page for chunk in chunks} == {1, 2}
    for chunk in chunks:
        expected = "Returns" if chunk.page == 1 else "Warranty"
        assert chunk.section == expected


def test_non_whitespace_content_is_preserved_as_a_subsequence() -> None:
    doc = _doc(
        PageContent(
            page=1,
            text="\n\n".join(
                f"Evidence sentence number {index} states useful facts."
                for index in range(40)
            ),
            section="Evidence",
        ),
        PageContent(page=2, text="Final page: 30 day refund window applies.", section=None),
    )
    chunks = chunk_document(doc, chunk_size=35, chunk_overlap=7, doc_id="doc-1")
    original = _nonspace(doc.text)
    joined = _nonspace("\n".join(chunk.text for chunk in chunks))
    assert _is_subsequence(original, joined), (
        "chunking dropped or reordered source content"
    )


def test_no_chunk_exceeds_size_tolerance() -> None:
    doc = _doc(
        PageContent(
            page=1,
            text="\n\n".join(
                f"Sentence {index}: the policy covers ordinary household usage."
                for index in range(50)
            ),
        )
    )
    chunks = chunk_document(doc, chunk_size=40, chunk_overlap=8, doc_id="doc-1")
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.token_count <= 40 * 1.25


def test_overlap_tail_is_carried_into_the_next_chunk() -> None:
    doc = _doc(
        PageContent(
            page=None,
            text="\n\n".join(
                [
                    "Alpha one two three four.",
                    "Bravo five six seven eight.",
                    "Charlie nine ten eleven twelve.",
                    "Delta thirteen fourteen fifteen sixteen.",
                ]
            ),
        )
    )
    chunks = chunk_document(doc, chunk_size=12, chunk_overlap=5, doc_id="doc-1")
    assert len(chunks) > 1
    tail_words = chunks[0].text.split()[-4:]
    assert any(word in chunks[1].text for word in tail_words), (
        "expected the previous chunk's tail in the next chunk"
    )


def test_orphans_are_attached_and_long_sentences_are_hard_split() -> None:
    doc = _doc(
        PageContent(
            page=1,
            text="Tiny bit.\n\n" + " ".join(f"word{index}" for index in range(120)),
        )
    )
    chunks = chunk_document(
        doc, chunk_size=10, chunk_overlap=3, min_chunk_chars=40, doc_id="doc-1"
    )
    assert len(chunks) > 5
    assert all(chunk.token_count <= 10 * 1.25 for chunk in chunks)
    assert "Tiny bit." in chunks[0].text
    original = _nonspace(doc.text)
    joined = _nonspace("\n".join(chunk.text for chunk in chunks))
    assert _is_subsequence(original, joined)


def test_count_tokens_handles_empty_text() -> None:
    assert count_tokens("") == 0
    assert count_tokens("hello world") >= 1


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_invalid_chunk_size_is_rejected(chunk_size: int) -> None:
    with pytest.raises(ValueError):
        chunk_document(_doc(PageContent(page=1, text="some text")), chunk_size=chunk_size, doc_id="doc-1")
