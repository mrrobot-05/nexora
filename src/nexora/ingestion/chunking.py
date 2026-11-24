"""Token-aware, structure-preserving document chunker.

Pages are hard boundaries: a chunk never spans two :class:`PageContent` entries.
Within a page, text is split on blank lines, then on sentence boundaries, then
(when a single sentence is pathological) on token boundaries. Pieces are greedily
packed to ``chunk_size`` tokens with a ``chunk_overlap``-token tail carried over
from the previous chunk. Output is fully deterministic.
"""

from __future__ import annotations

import math
import re
from typing import Any

from nexora.models import Chunk, LoadedDocument

_UNSET = object()
_NO_TOKENIZER = object()
_tokenizer: Any = _UNSET

_BLANK_LINE = re.compile(r"\n[ \t]*\n+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# A tail cut at a sentence boundary can start with a bare punctuation token.
_LEADING_SEED_PUNCT_RE = re.compile(r"^[\s.,;:!?)\]-]+")


def _get_tokenizer() -> Any:
    """Return a cached tiktoken encoding, or a sentinel when unavailable."""

    global _tokenizer
    if _tokenizer is _UNSET:
        try:
            import tiktoken

            _tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception:
            # No network / no cached BPE file: use the documented heuristic.
            _tokenizer = _NO_TOKENIZER
    return _tokenizer


def tokenizer_name() -> str:
    """Return the tokenizer in use (useful in diagnostics/tests)."""

    return "cl100k_base" if _get_tokenizer() is not _NO_TOKENIZER else "chars/4 heuristic"


def count_tokens(text: str) -> int:
    """Count tokens with tiktoken's ``cl100k_base`` when available.

    Fallback heuristic: one token per four characters (rounded up), which is a
    documented approximation for English text. Empty text counts as zero.
    """

    if not text:
        return 0
    encoding = _get_tokenizer()
    if encoding is not _NO_TOKENIZER:
        return len(encoding.encode(text))
    return max(1, math.ceil(len(text) / 4))


def _tail_tokens(text: str, count: int) -> str:
    """Return the trailing ``count`` tokens of ``text`` (or words as fallback)."""

    if count <= 0 or not text:
        return ""
    encoding = _get_tokenizer()
    if encoding is not _NO_TOKENIZER:
        tokens = encoding.encode(text)[-count:]
        return encoding.decode(tokens).strip() if tokens else ""
    words = text.split()
    return " ".join(words[-count:]) if words else ""


def _join(prefix: str, piece: str) -> str:
    return f"{prefix}\n\n{piece}" if prefix else piece


def _hard_split(sentence: str, chunk_size: int) -> list[str]:
    """Split one overlong sentence into token-bounded pieces, losing no text."""

    encoding = _get_tokenizer()
    if encoding is not _NO_TOKENIZER:
        tokens = encoding.encode(sentence)
        return [
            encoding.decode(tokens[start : start + chunk_size]).strip()
            for start in range(0, len(tokens), chunk_size)
        ]

    max_chars = max(1, chunk_size * 4)  # documented ~4 chars/token heuristic
    pieces: list[str] = []
    current: list[str] = []

    def emit() -> None:
        if current:
            pieces.append(" ".join(current))
            current.clear()

    for word in sentence.split():
        while len(word) > max_chars:  # pathological single word
            emit()
            pieces.append(word[:max_chars])
            word = word[max_chars:]
        added = len(word) + (1 if current else 0)
        if current and sum(len(part) for part in current) + added > max_chars:
            emit()
        current.append(word)
    emit()
    return [piece for piece in pieces if piece]


def _atomic_blocks(text: str, chunk_size: int) -> list[str]:
    """Reduce a page to indivisible pieces of at most ``chunk_size`` tokens."""

    blocks: list[str] = []
    for block in _BLANK_LINE.split(text):
        block = block.strip()
        if not block:
            continue
        if count_tokens(block) <= chunk_size:
            blocks.append(block)
            continue
        for sentence in _SENTENCE_END.split(block):
            sentence = sentence.strip()
            if not sentence:
                continue
            if count_tokens(sentence) <= chunk_size:
                blocks.append(sentence)
            else:
                blocks.extend(_hard_split(sentence, chunk_size))
    return blocks


def _trim_seed(seed: str, piece: str, chunk_size: int) -> str:
    """Shrink an overlap tail until ``seed + piece`` fits in one chunk."""

    while seed and count_tokens(_join(seed, piece)) > chunk_size:
        words = seed.split()
        if len(words) <= 1:
            break
        seed = " ".join(words[max(1, len(words) // 4) :])
    return seed


def _overlap_seed(tail: str, piece: str, chunk_size: int) -> str:
    """Return a clean overlap seed, dropping leading punctuation-only tokens.

    Stripping is safe: the tail is duplicated from the previous chunk, so the
    punctuation still lives there. An empty seed simply means no overlap for
    this chunk. ``_trim_seed`` is re-cleaned because dropping leading words can
    expose a punctuation token that was not at the front of the raw tail.
    """

    def clean(seed: str) -> str:
        return _LEADING_SEED_PUNCT_RE.sub("", seed)

    return clean(_trim_seed(clean(tail), piece, chunk_size))


def chunk_document(
    doc: LoadedDocument,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    min_chunk_chars: int = 40,
    doc_id: str,
) -> list[Chunk]:
    """Chunk a loaded document into provenance-carrying :class:`Chunk` objects.

    ``chunk_overlap`` is clamped to ``[0, chunk_size - 1]``. A page is never
    merged with another page; the ``section`` stored on a chunk is the section
    active where that chunk starts.
    """

    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    overlap = min(max(0, chunk_overlap), chunk_size - 1)
    min_chars = max(0, min_chunk_chars)

    raw_chunks: list[dict[str, Any]] = []
    for page_index, page in enumerate(doc.pages):
        pieces = _atomic_blocks(page.text, chunk_size)
        if not pieces:
            continue
        page_chunks: list[dict[str, Any]] = []
        current = ""
        tail = ""
        for piece in pieces:
            if not current:
                candidate = _join(_overlap_seed(tail, piece, chunk_size), piece)
                current = candidate if count_tokens(candidate) <= chunk_size else piece
                continue
            candidate = _join(current, piece)
            if count_tokens(candidate) <= chunk_size:
                current = candidate
                continue
            page_chunks.append(
                {
                    "text": current,
                    "page": page.page,
                    "section": page.section,
                    "boundary": page_index,
                }
            )
            tail = _tail_tokens(current, overlap)
            next_chunk = _join(_overlap_seed(tail, piece, chunk_size), piece)
            current = next_chunk if count_tokens(next_chunk) <= chunk_size else piece

        if current:
            page_chunks.append(
                {
                    "text": current,
                    "page": page.page,
                    "section": page.section,
                    "boundary": page_index,
                }
            )

        # Attach orphans to the preceding chunk on the same page; never drop text.
        for item in page_chunks:
            is_orphan = len(item["text"].strip()) < min_chars
            previous = raw_chunks[-1] if raw_chunks else None
            fits = previous is not None and (
                count_tokens(_join(previous["text"], item["text"])) <= chunk_size
            )
            if (
                is_orphan
                and previous is not None
                and previous["boundary"] == item["boundary"]
                and fits
            ):
                previous["text"] = _join(previous["text"], item["text"])
            else:
                raw_chunks.append(item)

    result: list[Chunk] = []
    for index, item in enumerate(raw_chunks):
        text = item["text"].strip()
        if not text:
            continue
        result.append(
            Chunk(
                chunk_id=f"{doc_id}::c{index:04d}",
                doc_id=doc_id,
                text=text,
                page=item["page"],
                section=item["section"],
                chunk_index=index,
                token_count=count_tokens(text),
                metadata={},
            )
        )
    return result
