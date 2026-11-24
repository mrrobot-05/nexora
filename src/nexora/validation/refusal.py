"""Conservative detection of a refusal emitted as answer text.

A model sometimes writes the abstention sentence (or a variant of it) as its
answer and attaches a real citation. The citation then passes verification, so
the run is labelled "answered" even though the model refused. This module
recognises a *whole-answer* refusal only: a refusal phrase buried in an
otherwise substantive answer is deliberately ignored.

The module is self-contained (no imports from :mod:`validation.citations`) to
avoid a cycle: ``citations → policy → refusal``. Every pattern is anchored and
matches a complete short sentence; citation markers and quoted evidence spans
are stripped first, because a refusal often appends ``[1] "quote explaining
the gap"``.
"""

from __future__ import annotations

import re
import unicodedata

_MARKER_RE = re.compile(r"\[[^\[\]]*\]")
_QUOTED_SPAN_RE = re.compile(r'"[^"]*"')
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_FIXED_ABSTENTION_RE = re.compile(
    r"^i\s+don't\s+have\s+enough\s+reliable\s+evidence\s+in\s+the\s+provided\s+"
    r"documents\s+to\s+answer\s+that[.!]?$",
    re.IGNORECASE,
)

# Anchored, whole-sentence patterns. Each covers one of the phrases used by the
# refusal taxonomy: "does not contain", "no information", "cannot be determined
# from", "not specified in the provided", "I don't know", "unable to answer".
_REFUSAL_SENTENCE_RE: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^i\s+(?:do\s+not|don't)\s+have\s+(?:enough\s+|sufficient\s+)?"
        r"(?:reliable\s+)?(?:evidence|information|data)"
        r"(?:\s+in\s+the\s+(?:provided|available)\s+(?:documents?|context))?"
        r"(?:\s+to\s+answer\s+(?:that|this))?[.!]?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:the\s+)?(?:provided\s+|available\s+)?"
        r"(?:context|documents?|evidence|passages?|text|source)\s+"
        r"(?:does\s+not|do\s+not|doesn't|don't)\s+contain\s+"
        r"(?:the\s+)?(?:answer|information|relevant\s+information|details?|data)"
        r"(?:\s+in\s+the\s+(?:provided\s+)?(?:context|documents?))?[.!]?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:there\s+is\s+)?no\s+information\b[^,.!?]{0,80}"
        r"\b(?:provided|documents?|context|passages?)\b[^,.!?]*[.!]?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:it|this|the\s+answer)\s+cannot\s+be\s+determined\s+from"
        r"\s+(?:the\s+)?(?:provided\s+)?(?:context|documents?|evidence)[.!]?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:(?:it|this|that|the\s+answer)\s+(?:is\s+)?)?not\s+specified\s+in\s+the\s+provided"
        r"\s+(?:context|documents?|material)[.!]?$",
        re.IGNORECASE,
    ),
    re.compile(r"^i\s+don't\s+know(?:\s+(?:that|this))?[.!]?$", re.IGNORECASE),
    re.compile(
        r"^(?:i(?:'m|\s+am)\s+)?unable\s+to\s+answer(?:\s+(?:that|this))?"
        r"(?:\s+question)?[.!]?$",
        re.IGNORECASE,
    ),
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _is_refusal_sentence(sentence: str) -> bool:
    value = _normalize(sentence)
    if not value:
        return False
    if _FIXED_ABSTENTION_RE.fullmatch(value):
        return True
    return any(pattern.fullmatch(value) for pattern in _REFUSAL_SENTENCE_RE)


def is_refusal(answer: str | None) -> bool:
    """True when *answer* consists solely of refusal language.

    Citation markers and double-quoted evidence spans are removed before
    classification, so ``"... to answer that. [1] \\"not covered here.\\""``
    is recognised while a substantive claim that merely contains a refusal
    phrase is left alone. An empty answer is not a refusal.
    """
    if not answer or not answer.strip():
        return False
    cleaned = _normalize(_QUOTED_SPAN_RE.sub(" ", _MARKER_RE.sub(" ", answer)))
    if not cleaned:
        return False
    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    if not sentences:
        return False
    # Every remaining sentence must itself be a refusal; this is what keeps a
    # refusal phrase inside an otherwise substantive answer from triggering.
    return all(_is_refusal_sentence(sentence) for sentence in sentences)


__all__ = ["is_refusal"]
