"""Overlap-tail edge cases when a chunk cut lands on a sentence boundary."""

from __future__ import annotations

import re

import pytest

from nexora.ingestion import chunking
from nexora.ingestion.chunking import chunk_document, count_tokens
from nexora.models import LoadedDocument, PageContent

_SENTENCES = [
    "The company maintains a comprehensive employee handbook.",
    "Employees receive ten paid vacation days per year.",
    "Employees receive 10 paid sick days each calendar year.",
    "Health insurance coverage begins on the first day of employment.",
    "The standard workweek consists of forty hours across five days.",
    "All full time staff are eligible for the retirement matching program.",
    "Requests for time off must be submitted two weeks in advance.",
    "The human resources department reviews every benefit claim carefully.",
    "Managers are required to approve all expenses within five business days.",
    "Training sessions are held quarterly for every member of the team.",
]

_PUNCT_ONLY_TOKEN = re.compile(r"^[.,;:!?)\]-]+$")


def _doc() -> LoadedDocument:
    return LoadedDocument(
        filename="handbook.txt",
        mime="text/plain",
        pages=[PageContent(page=None, text="\n\n".join(_SENTENCES), section="Benefits")],
    )


def _first_token(text: str) -> str:
    words = text.split()
    return words[0] if words else ""


def test_sentence_boundary_no_longer_starts_chunk_with_bare_period() -> None:
    # Reproduced case: chunk_index=2 used to start with '.\n\nEmployees receive...'.
    chunks = chunk_document(_doc(), chunk_size=23, chunk_overlap=12, doc_id="doc-1")
    third = next(chunk for chunk in chunks if chunk.chunk_index == 2)
    assert not third.text.startswith(".")
    assert third.text.startswith("Employees receive 10 paid sick days each calendar year.")


def test_no_chunk_starts_with_punctuation_only_token() -> None:
    chunks = chunk_document(_doc(), chunk_size=23, chunk_overlap=12, doc_id="doc-1")
    assert chunks
    for chunk in chunks:
        assert not _PUNCT_ONLY_TOKEN.match(_first_token(chunk.text)), (
            f"chunk {chunk.chunk_index} starts with {_first_token(chunk.text)!r}"
        )


def test_no_punctuation_only_start_across_many_window_alignments() -> None:
    for chunk_size in range(16, 41):
        for overlap in range(1, 14):
            chunks = chunk_document(
                _doc(), chunk_size=chunk_size, chunk_overlap=overlap, doc_id="doc-1"
            )
            for chunk in chunks:
                assert not _PUNCT_ONLY_TOKEN.match(_first_token(chunk.text)), (
                    f"chunk_size={chunk_size} overlap={overlap} "
                    f"chunk {chunk.chunk_index}: {chunk.text[:40]!r}"
                )


def test_overlap_is_still_carried_when_possible() -> None:
    chunks = chunk_document(_doc(), chunk_size=23, chunk_overlap=12, doc_id="doc-1")
    assert len(chunks) > 2
    previous_tail = set(chunks[0].text.split()[-6:])
    assert previous_tail & set(chunks[1].text.split()), "overlap seed was dropped entirely"


def test_all_source_sentences_appear_verbatim_in_some_chunk() -> None:
    chunks = chunk_document(_doc(), chunk_size=23, chunk_overlap=12, doc_id="doc-1")
    combined = "\n\n".join(chunk.text for chunk in chunks)
    for sentence in _SENTENCES:
        assert sentence in combined, f"source sentence lost: {sentence!r}"


def test_token_count_never_exceeds_chunk_size() -> None:
    chunks = chunk_document(_doc(), chunk_size=23, chunk_overlap=12, doc_id="doc-1")
    for chunk in chunks:
        assert chunk.token_count <= 23
        assert chunk.token_count == count_tokens(chunk.text)


def test_empty_seed_after_punctuation_strip_skips_overlap() -> None:
    # A one-token tail consisting solely of the sentence-ending period must
    # disappear rather than being emitted as a standalone '.' line.
    chunks = chunk_document(_doc(), chunk_size=23, chunk_overlap=1, doc_id="doc-1")
    assert len(chunks) > 1
    for chunk in chunks:
        assert not chunk.text.startswith(".")
        assert not _PUNCT_ONLY_TOKEN.match(_first_token(chunk.text))


def test_fallback_tokenizer_also_avoids_punctuation_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(chunking, "_tokenizer", chunking._NO_TOKENIZER)
    chunks = chunk_document(_doc(), chunk_size=40, chunk_overlap=6, doc_id="doc-1")
    for chunk in chunks:
        assert not _PUNCT_ONLY_TOKEN.match(_first_token(chunk.text))
