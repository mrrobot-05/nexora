"""Citation parsing, quote verification and grounded-claim heuristics.

Everything in this module is pure: no I/O, no LLM calls and no global state.
The graph renders retrieved passages as numbered blocks and asks the model to
cite them inline; this module checks that those markers resolve, that the
quotes following them really occur in the cited passage, and that the prose
around them is supported rather than merely decorated with a marker.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from nexora.models import Citation, RetrievedChunk, ValidationResult
from nexora.validation.injection import is_redaction_marker
from nexora.validation.policy import AbstentionInputs, should_abstain

ABSTENTION_MESSAGE = (
    "I don't have enough reliable evidence in the provided documents to answer that."
)

#: Short quotes are too easy to match by chance; they must be verbatim substrings.
MIN_FUZZY_TOKENS = 6
DEFAULT_FUZZY_THRESHOLD = 0.8
DEFAULT_QUOTE_WINDOW = 320

#: Sentence-level paraphrase fallback. A sentence needs at least this many
#: content tokens and this much containment of its own token set in the *single*
#: cited chunk. Numbers/dates must additionally appear verbatim in that chunk.
MIN_CONTAINMENT_TOKENS = 6
#: Raised from 0.75 after the adversarial review: the audit's role-swap
#: counterexample scores 0.75 and must not count as support. The only legitimate
#: containment case in the postfix report (q029) scored 0.9167, so 0.85 keeps it.
CONTAINMENT_THRESHOLD = 0.85

# Abbreviations that must not be mistaken for sentence boundaries.
_ABBREVIATIONS = (
    "e.g",
    "i.e",
    "dr",
    "mr",
    "mrs",
    "ms",
    "prof",
    "sr",
    "jr",
    "inc",
    "ltd",
    "llc",
    "co",
    "corp",
    "vs",
    "etc",
    "no",
    "st",
    "mt",
    "fig",
    "approx",
    "dept",
    "u.s",
    "u.k",
    "a.m",
    "p.m",
)
_ABBREV_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(item) for item in _ABBREVIATIONS) + r")\.",
    re.IGNORECASE,
)
_DECIMAL_RE = re.compile(r"(?<=\d)\.(?=\d)")
_MARKER_RE = re.compile(r"\[([^\[\]]*)\]")
_INDEX_LIST_RE = re.compile(r"\s*\d+(?:\s*,\s*\d+)*\s*\Z")
_TOKEN_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)?", re.UNICODE)
# Numeric/date tokens: "30", "1.75", "2022-06-01", "$28" -> "28".
_NUMERIC_RE = re.compile(r"(?<!\d)\d+(?:[.,/-]\d+)*(?!\d)")

# Number words are normalised to digits in both the answer sentence and the
# chunk before any comparison, so "ninety days" cannot verify "30 days".
_NUMBER_WORDS: dict[str, int] = {
    **{
        name: value
        for value, name in enumerate(
            (
                "zero",
                "one",
                "two",
                "three",
                "four",
                "five",
                "six",
                "seven",
                "eight",
                "nine",
                "ten",
                "eleven",
                "twelve",
                "thirteen",
                "fourteen",
                "fifteen",
                "sixteen",
                "seventeen",
                "eighteen",
                "nineteen",
                "twenty",
            )
        )
    },
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
    "thousand": 1000,
}
_TENS = frozenset({"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"})
_NUMBER_WORD_RE = re.compile(
    r"\b(?:" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_COMPOUND_NUMBER_RE = re.compile(
    r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-"
    r"(one|two|three|four|five|six|seven|eight|nine)\b",
    re.IGNORECASE,
)


def _normalize_numbers(text: str) -> str:
    """Map number words (including hyphenated 21..99) and ``%`` to digits."""

    def compound(match: re.Match[str]) -> str:
        tens = _NUMBER_WORDS[match.group(1).casefold()]
        units = _NUMBER_WORDS[match.group(2).casefold()]
        return str(tens + units)

    normalized = _COMPOUND_NUMBER_RE.sub(compound, text)
    normalized = _NUMBER_WORD_RE.sub(
        lambda match: str(_NUMBER_WORDS[match.group(0).casefold()]), normalized
    )
    return normalized.replace("%", " % ")


#: How a claim sentence was grounded. ``containment`` is the new paraphrase path.
SupportMethod = Literal["exact", "fuzzy", "containment", "none"]

# Light stop-word list used only for fuzzy content-token comparison.
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "more",
        "most",
        "must",
        "not",
        "of",
        "on",
        "or",
        "our",
        "out",
        "she",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_BOUNDARY_RE = re.compile(r"(?<=[.!?])[\"'”’)\]]?\s+")
# A sentence may end with punctuation *inside* a closing quote or bracket:
# '[1] "verbatim words." I cannot ...' must split into two claims.
_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])["\'”’)\]]?\s+|\n+')
_PUNCT_EDGE_RE = re.compile(r"^[\s.,;:!?\"'“”‘’()\[\]-]+|[\s.,;:!?\"'“”‘’()\[\]-]+$")
# A marker may sit *inside* a quotation ("... evidence [1]" verbatim) rather
# than before it. These helpers locate the enclosing quote on either side.
_AFTER_MARKER_SKIP_RE = re.compile(r"(?:\[[^\[\]]*\]|[\s\-–—])+")

_HEDGE_PATTERNS = (
    re.compile(r"^based\s+on\s+(?:the\s+)?(?:provided|attached|available|above|given)", re.I),
    re.compile(r"^according\s+to\s+(?:the\s+)?(?:provided|attached|available|document)", re.I),
    # "I cannot ..." is a *claim*, not framing: only the whole-answer refusal
    # path in validation/refusal.py may remove it from the support denominator.
    re.compile(r"^i\s+(?:do\s+not|don't|am\s+unable\s+to)\b", re.I),
    re.compile(r"^the\s+(?:provided|available|attached|above)\s+", re.I),
    re.compile(r"^(?:in\s+summary|in\s+conclusion|overall|note\s+that|please\s+note)\b", re.I),
    re.compile(r"^(?:as\s+an?\s+)?ai\s+(?:language\s+)?model\b", re.I),
    re.compile(r"^i\s+(?:have\s+)?(?:insufficient|no)\s+(?:evidence|information|data)\b", re.I),
)


@dataclass(frozen=True)
class MarkerRef:
    """One numeric bracket marker found in an answer.

    ``span`` covers the whole bracket token, so ``[1,2]`` yields two refs with
    the same span. Offsets are into the original answer string.
    """

    index: int
    span: tuple[int, int]


@dataclass(frozen=True)
class QuoteMatch:
    """Result of checking a quote against one passage."""

    matched: bool
    method: Literal["exact", "fuzzy", "none"]
    score: float


@dataclass(frozen=True)
class ClaimSupportDetail:
    """Rich outcome of sentence-level claim verification.

    ``methods`` is aligned with the non-hedge sentences of the answer (in
    order); ``counts`` always contains all four method keys, including zeros.
    """

    ratio: float
    offending: list[str]
    methods: list[SupportMethod]
    counts: dict[str, int]


@dataclass(frozen=True)
class CitationParseResult:
    """Structured outcome of :func:`parse_citations`."""

    citations: list[Citation]
    problems: list[str]
    marker_count: int
    distinct_indices: int


def normalize_ws(text: str) -> str:
    """NFKC-normalize *text*, collapse whitespace runs and strip the result."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _sentinel(text: str, token: str, values: list[str]) -> str:
    """Replace a literal with a private-use sentinel so splitters ignore it."""
    out = text
    for match in reversed(list(re.finditer(re.escape(token), out, re.IGNORECASE))):
        placeholder = f"\ue000{len(values)}\ue001"
        values.append(match.group(0))
        out = out[: match.start()] + placeholder + out[match.end() :]
    return out


def split_sentences(text: str) -> list[str]:
    """Split *text* into sentences without breaking abbreviations or decimals.

    Sentence-ending punctuation followed by whitespace is the boundary. Known
    abbreviations (``e.g.``, ``i.e.``, ``Dr.``, ``Inc.``, ...) and decimal
    points are masked before splitting and restored afterwards.
    """
    if not text.strip():
        return []
    protected = text
    originals: list[str] = []
    for abbreviation in _ABBREVIATIONS:
        protected = _sentinel(protected, f"{abbreviation}.", originals)

    def _decimal(match: re.Match[str]) -> str:
        placeholder = f"\ue000{len(originals)}\ue001"
        originals.append(match.group(0))
        return placeholder

    protected = _DECIMAL_RE.sub(_decimal, protected)
    pieces = _SENTENCE_SPLIT_RE.split(protected)
    restored: list[str] = []
    for piece in pieces:
        value = piece
        for number, original in enumerate(originals):
            value = value.replace(f"\ue000{number}\ue001", original)
        value = value.strip()
        if value:
            restored.append(value)
    return restored


def parse_markers(text: str) -> list[MarkerRef]:
    """Extract numeric citation markers from *text*.

    Recognizes ``[1]``, ``[1,2]`` and ``[1][2]``. Bracketed prose such as
    ``[citation needed]`` is ignored, as are markdown links (``[text](url)``)
    because their label is not a pure digit list. Index validity (``[0]`` or
    out-of-range values) is decided later, at resolution time.
    """
    markers: list[MarkerRef] = []
    for match in _MARKER_RE.finditer(text):
        content = match.group(1)
        if not _INDEX_LIST_RE.fullmatch(content):
            continue
        for number in re.findall(r"\d+", content):
            markers.append(MarkerRef(int(number), match.span()))
    return markers


def _quote_role(text: str, index: int) -> str:
    """Classify the quote character at *index* as ``open``/``close``/``""``.

    Curly quotes carry their role in the code point. Straight quotes are
    ambiguous, so neighbouring characters decide: a quote at a word boundary
    opens, one after a word (or a marker) closes. Apostrophes inside words are
    ignored so possessives never masquerade as delimiters.
    """
    char = text[index]
    if char not in ('"', "'", "\u201c", "\u201d", "\u2018", "\u2019"):
        return ""
    if char in ("\u201c", "\u2018"):
        return "open"
    if char in ("\u201d", "\u2019"):
        prev = text[index - 1] if index > 0 else ""
        nxt = text[index + 1] if index + 1 < len(text) else ""
        if char == "\u2019" and prev.isalnum() and nxt.isalnum():
            return ""  # curly apostrophe, e.g. "company’s"
        return "close"
    prev = text[index - 1] if index > 0 else ""
    nxt = text[index + 1] if index + 1 < len(text) else ""
    if char == "'" and prev.isalnum() and nxt.isalnum():
        return ""  # straight apostrophe, e.g. "company's"
    if not prev or prev.isspace() or prev in "([{-–—":
        return "open"
    return "close"


def extract_quote(text: str, marker_end: int, window: int = 320) -> str:
    """Return the text supporting a marker ending at ``marker_end``.

    Normally the supporting quote is the sentence immediately *after* the
    marker, up to ``window`` characters and cut at a sentence boundary. Any
    marker tokens (and whitespace/dashes) directly after the marker are skipped
    first, so ``[1][1] "evidence"`` behaves like ``[1] "evidence"``.

    When the marker sits *inside* a quotation -- an unmatched opening quote
    precedes it and a closing quote follows it -- the enclosing quoted text is
    the evidence instead, with markers stripped out. A marker immediately
    followed by a closing quote counts as inside the quote as well. When the
    marker ends an answer (nothing meaningful follows), the sentence *before*
    the marker is used as the final fallback.
    """
    before_start = max(0, marker_end - window)
    after_limit = min(len(text), marker_end + window)

    # Find the nearest unmatched opening quote before the marker.
    opening = -1
    for index in range(marker_end - 1, before_start - 1, -1):
        role = _quote_role(text, index)
        if role == "close":
            break
        if role == "open":
            opening = index
            break

    if opening >= 0:
        closing = -1
        for index in range(marker_end, after_limit):
            if _quote_role(text, index) == "close":
                closing = index
                break
        if closing >= 0:
            enclosed = text[opening + 1 : closing]
            quote = _cut_to_boundary(enclosed, window)
            quote = _MARKER_RE.sub("", quote)
            return _PUNCT_EDGE_RE.sub("", quote).strip()

    after = text[marker_end:after_limit]
    skipped = _AFTER_MARKER_SKIP_RE.match(after)
    if skipped:
        after = after[skipped.end() :]
    leading = after.lstrip()
    # A marker followed by a sentence terminator ends its sentence; the
    # supporting evidence is therefore the sentence *before* the marker.
    sentence_final = not leading or leading.startswith((".", "!", "?"))
    if sentence_final:
        before = text[:marker_end]
        sentences = split_sentences(before)
        quote = _cut_to_boundary(sentences[-1] if sentences else before[-window:], window)
    else:
        sentences = split_sentences(leading)
        quote = _cut_to_boundary(sentences[0] if sentences else leading, window)
    quote = _MARKER_RE.sub("", quote)
    quote = _PUNCT_EDGE_RE.sub("", quote).strip()
    return quote


def _cut_to_boundary(text: str, window: int) -> str:
    """Trim *text* to *window* chars, preferring a sentence boundary."""
    if len(text) <= window:
        return text
    head = text[:window]
    boundaries = [match.end() for match in re.finditer(r"[.!?](?=\s|$)", head)]
    if boundaries and boundaries[-1] >= window * 0.4:
        return head[: boundaries[-1]]
    last_space = head.rfind(" ")
    return head[:last_space] if last_space > window * 0.5 else head


def _content_tokens(text: str) -> list[str]:
    """Lowercase content tokens with stopwords and punctuation removed."""
    normalized = unicodedata.normalize("NFKD", text).casefold()
    return [
        token
        for token in _TOKEN_RE.findall(normalized)
        if token not in _STOPWORDS and len(token) > 1
    ]


def _containment_tokens(text: str) -> list[str]:
    """Content tokens with number words normalised (containment path only)."""
    return _content_tokens(_normalize_numbers(text))


def _shingles(tokens: Sequence[str]) -> set[tuple[str, str]]:
    return set(zip(tokens, tokens[1:], strict=False))


def _token_edit_distance(left: Sequence[str], right: Sequence[str]) -> int:
    """Levenshtein distance over content tokens (one edit = cost 1)."""
    previous = list(range(len(right) + 1))
    for row, left_token in enumerate(left, start=1):
        current = [row]
        for column, right_token in enumerate(right, start=1):
            current.append(
                min(
                    previous[column] + 1,  # deletion
                    current[column - 1] + 1,  # insertion
                    previous[column - 1] + int(left_token != right_token),  # substitution
                )
            )
        previous = current
    return previous[-1]


def _nearest_span_edits(quote_tokens: Sequence[str], chunk_tokens: Sequence[str]) -> int:
    """Fewest token edits turning a same-length chunk window into the quote."""
    width = len(quote_tokens)
    best = width + 1
    for size in (width - 1, width, width + 1):
        if size < 1 or size > len(chunk_tokens):
            continue
        for start in range(len(chunk_tokens) - size + 1):
            distance = _token_edit_distance(quote_tokens, chunk_tokens[start : start + size])
            if distance < best:
                best = distance
            if best == 0:
                return 0
    return best


def _quote_match(
    quote: str,
    chunk_text: str,
    *,
    fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD,
) -> QuoteMatch:
    """Classify a quote against its own chunk.

    ``exact`` means a true substring after whitespace/case normalisation;
    a one-token edit (substitution, insertion or deletion) or a reordering is
    ``fuzzy``; weaker overlap is ``none``. Sentence-level ``containment`` is a
    separate fallback in :func:`claim_support_detailed`.
    """
    normalized_quote = normalize_ws(quote).casefold().strip(".,;:!?\"'“”‘’()[]")
    normalized_chunk = normalize_ws(chunk_text).casefold()
    if normalized_quote and normalized_quote in normalized_chunk:
        return QuoteMatch(True, "exact", 1.0)

    q_tokens = _content_tokens(quote)
    if not q_tokens or len(q_tokens) < MIN_FUZZY_TOKENS:
        return QuoteMatch(False, "none", 0.0)
    # A one-token edit must never rescue a changed quantity: "90 days" against
    # a chunk saying "30 days" is a false claim, not a fuzzy quote.
    quote_numbers = _numeric_tokens(quote)
    if quote_numbers:
        best_sentence = _best_matching_chunk_sentence(quote, chunk_text)
        if not set(quote_numbers) <= set(_numeric_tokens(best_sentence)):
            return QuoteMatch(False, "none", 0.0)
    c_tokens = _content_tokens(chunk_text)
    q_set, c_set = set(q_tokens), set(c_tokens)
    containment = len(q_set & c_set) / len(q_set)
    q_shingles, c_shingles = _shingles(q_tokens), _shingles(c_tokens)
    union = q_shingles | c_shingles
    jaccard = len(q_shingles & c_shingles) / len(union) if union else 0.0
    score = max(containment, jaccard)

    # A small edit or a reordering is a paraphrase, not an exact quote. The
    # explicit edit-distance check also catches one substituted word in texts
    # where the token-containment score alone falls below the fuzzy threshold.
    edits = _nearest_span_edits(q_tokens, c_tokens)
    if edits <= 1:
        return QuoteMatch(True, "fuzzy", round(max(score, 1 - edits / len(q_tokens)), 4))
    if score >= fuzzy_threshold:
        return QuoteMatch(True, "fuzzy", round(score, 4))
    return QuoteMatch(False, "none", round(score, 4))


def verify_quote(
    quote: str,
    chunk_text: str,
    *,
    fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD,
) -> QuoteMatch:
    """Check whether *quote* is supported by *chunk_text*.

    Delegates to :func:`_quote_match`: exact means a true substring after
    whitespace/case normalisation, a small edit or a reordering is fuzzy, and
    anything weaker is none. Quotes with fewer than
    :data:`MIN_FUZZY_TOKENS` content tokens are only accepted on exact match.
    """
    return _quote_match(quote, chunk_text, fuzzy_threshold=fuzzy_threshold)


def parse_citations(answer: str, passages: Sequence[RetrievedChunk]) -> CitationParseResult:
    """Resolve answer markers against the numbered retrieval passages.

    Unresolvable indices (``0``, negatives, out-of-range values) are dropped
    and described in ``problems``. Duplicate indices keep the first occurrence.
    The returned citations are sorted by marker index.
    """
    markers = parse_markers(answer)
    citations: list[Citation] = []
    problems: list[str] = []
    seen: set[int] = set()
    for marker in markers:
        index = marker.index
        if index < 1 or index > len(passages):
            problems.append(
                f"citation marker [{index}] has no matching passage "
                f"(valid range: 1..{len(passages)})"
            )
            continue
        if index in seen:
            continue
        seen.add(index)
        passage = passages[index - 1]
        citations.append(
            Citation(
                index=index,
                chunk_id=passage.chunk_id,
                doc_id=passage.doc_id,
                filename=passage.filename,
                page=passage.page,
                quote=extract_quote(answer, marker.span[1]),
            )
        )
    citations.sort(key=lambda citation: citation.index)
    return CitationParseResult(
        citations=citations,
        problems=problems,
        marker_count=len(markers),
        distinct_indices=len({marker.index for marker in markers}),
    )


def quote_verification_counts(answer: str, passages: Iterable[RetrievedChunk]) -> tuple[int, int]:
    """``(verified, total)`` quote checks, one per *marker occurrence*.

    ``parse_citations`` deliberately keeps one ``Citation`` per distinct index
    for the finalised payload. The trust gate must not inherit that dedupe:
    ``[1] "bad" ... [1] "good"`` has two quotes and both must be checked.
    """
    items = list(passages)
    verified = 0
    total = 0
    markers = parse_markers(answer)
    sentences = split_sentences(answer)
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for sentence in sentences:
        start = answer.find(sentence, cursor)
        start = start if start >= 0 else cursor
        end = start + len(sentence)
        ranges.append((start, end))
        cursor = end
    for marker in markers:
        total += 1
        if not 1 <= marker.index <= len(items):
            continue
        sentence, relative = next(
            (
                (sentence, marker.span[1] - start)
                for sentence, (start, end) in zip(sentences, ranges, strict=True)
                if start <= marker.span[0] < end
            ),
            (answer, marker.span[1]),
        )
        quote = extract_quote(sentence, relative)
        if verify_quote(quote, items[marker.index - 1].text).matched:
            verified += 1
    return verified, total


def quote_match_ratio(
    citations: Iterable[Citation],
    passages: Iterable[RetrievedChunk],
    *,
    answer: str | None = None,
) -> float:
    """Fraction of citation quotes verified against their own cited chunk.

    With *answer* supplied the ratio is computed per marker occurrence (the
    graph path). Without it the legacy per-distinct-citation behaviour is kept
    for external callers.
    """
    if answer is not None:
        verified, total = quote_verification_counts(answer, passages)
        return verified / total if total else 0.0

    by_chunk_id: Mapping[str, str] = {passage.chunk_id: passage.text for passage in passages}
    items = list(citations)
    if not items:
        return 0.0
    verified = sum(
        1
        for citation in items
        if citation.chunk_id in by_chunk_id
        and verify_quote(citation.quote, by_chunk_id[citation.chunk_id]).matched
    )
    return verified / len(items)


def _is_hedge(sentence: str) -> bool:
    value = sentence.strip().lstrip("-* ").strip()
    return any(pattern.search(value) for pattern in _HEDGE_PATTERNS)


def _numeric_tokens(sentence: str) -> list[str]:
    """Numbers and dates (number words normalised) that must survive verbatim."""
    return [match.group(0) for match in _NUMERIC_RE.finditer(_normalize_numbers(sentence))]


def _best_matching_chunk_sentence(sentence: str, chunk_text: str) -> str:
    """Chunk sentence with the highest content-token overlap with *sentence*.

    Numeric association and containment evidence use this same sentence: a
    claim may not borrow "30 days" from one sentence of a chunk and "90 days"
    from another. Markers are removed before tokenisation.
    """
    answer_tokens = set(_containment_tokens(_MARKER_RE.sub(" ", sentence)))
    if not answer_tokens:
        return chunk_text
    best = chunk_text
    best_score = -1.0
    for candidate in split_sentences(chunk_text):
        candidate_tokens = set(_containment_tokens(candidate))
        score = len(answer_tokens & candidate_tokens) / len(answer_tokens)
        if score > best_score:
            best, best_score = candidate, score
    return best


def _numeric_guard(sentence: str, chunk_text: str) -> bool:
    """Reject a paraphrase that changes or invents a number/date/quantity.

    Every number in the answer sentence must appear in the *same* chunk sentence
    selected for containment evidence, not merely anywhere in the chunk.
    """
    target = _best_matching_chunk_sentence(sentence, chunk_text)
    normalized = normalize_ws(_normalize_numbers(target)).casefold()
    for number in _numeric_tokens(_MARKER_RE.sub(" ", sentence)):
        pattern = rf"(?<!\d){re.escape(number)}(?!\d)"
        if re.search(pattern, normalized) is None:
            return False
    return True


def _containment_support(sentence: str, chunk_text: str) -> bool:
    """Sentence-level paraphrase support against one sentence of one chunk.

    Markers are removed before tokenisation so ``[1]`` digits cannot inflate
    the token count. The chunk sentence with the highest token overlap supplies
    both the containment ratio and the numeric guard (see
    :func:`_best_matching_chunk_sentence`). Short sentences are never supported
    by containment alone: two or three common words overlap by chance.
    """
    tokens = _containment_tokens(_MARKER_RE.sub(" ", sentence))
    if len(tokens) < MIN_CONTAINMENT_TOKENS:
        return False
    token_set = set(tokens)
    target = _best_matching_chunk_sentence(sentence, chunk_text)
    chunk_tokens = set(_containment_tokens(target))
    containment = len(token_set & chunk_tokens) / len(token_set)
    if containment < CONTAINMENT_THRESHOLD:
        return False
    return _numeric_guard(sentence, chunk_text)


def claim_support_detailed(
    answer: str,
    citations: Iterable[Citation],
    passages: Iterable[RetrievedChunk],
) -> ClaimSupportDetail:
    """Verify each claim sentence, recording how it was supported.

    Support methods, strongest first:

    ``exact`` / ``fuzzy``
        the parsed citation's quote verifies against its own chunk, unchanged;
    ``containment``
        no quote match, but the sentence has >= 6 content tokens, at least
        85% of them occur in the single best-matching sentence of the *same*
        cited chunk, and every (number-word-normalised) number/date in the
        sentence also occurs in that same chunk sentence;
    ``none``
        no valid marker, unresolvable marker, or insufficient overlap.

    Multiple markers are **not** unioned: support is granted when any single
    cited chunk satisfies the rule, so a fabrication cannot be assembled from
    fragments of several passages. Pure framing and refusals are excluded.
    """
    citation_by_index = {citation.index: citation for citation in citations}
    passage_by_chunk = {passage.chunk_id: passage.text for passage in passages}

    methods: list[SupportMethod] = []
    offending: list[str] = []
    for sentence in split_sentences(answer):
        if _is_hedge(sentence):
            continue
        method: SupportMethod = "none"
        for marker in parse_markers(sentence):
            citation = citation_by_index.get(marker.index)
            if citation is None:
                continue
            chunk_text = passage_by_chunk.get(citation.chunk_id)
            if chunk_text is None:
                continue
            # Verify the quote attached to *this* marker of this sentence. A
            # repeated [n] yields only one parsed Citation, so reusing
            # `citation.quote` would silently grade the second sentence on the
            # first sentence's evidence (the q045 mislabel).
            quote = extract_quote(sentence, marker.span[1])
            quote_match = verify_quote(quote, chunk_text)
            if quote_match.matched:
                method = "exact" if quote_match.method == "exact" else "fuzzy"
                break
            if _containment_support(sentence, chunk_text):
                method = "containment"
                break
        methods.append(method)
        if method == "none":
            offending.append(sentence.strip())

    supported = sum(1 for method in methods if method != "none")
    unsupported = len(methods) - supported
    ratio = unsupported / len(methods) if methods else 0.0
    counts = {name: methods.count(name) for name in ("exact", "fuzzy", "containment", "none")}
    return ClaimSupportDetail(round(ratio, 4), offending, methods, counts)


def claim_support(
    answer: str,
    citations: Iterable[Citation],
    passages: Iterable[RetrievedChunk],
) -> tuple[float, list[str]]:
    """Return ``(unsupported_ratio, offending_sentences)`` for *answer*.

    A compatibility wrapper around :func:`claim_support_detailed` with the
    richer exact/fuzzy/containment support set.
    """
    detail = claim_support_detailed(answer, citations, passages)
    return detail.ratio, detail.offending


def validate_answer(
    answer: str,
    passages: Sequence[RetrievedChunk],
    *,
    injection_detected: bool = False,
    min_quote_ratio: float = 0.5,
    max_unsupported: float = 0.3,
) -> tuple[list[Citation], ValidationResult]:
    """Parse, verify and score an answer against §6/§7 of the architecture."""
    parsed = parse_citations(answer, passages)
    q_ratio = quote_match_ratio(parsed.citations, passages, answer=answer)
    support = claim_support_detailed(answer, parsed.citations, passages)
    u_ratio = support.ratio

    reasons: list[str] = []
    if not passages:
        reasons.append("no retrieved evidence was available")
    if parsed.problems:
        reasons.append(
            f"{len(parsed.problems)} citation(s) could not be resolved: "
            + "; ".join(parsed.problems)
        )
    if q_ratio < min_quote_ratio:
        verified, total = quote_verification_counts(answer, passages)
        reasons.append(f"{total - verified} of {total} citation quotes could not be verified")
    if u_ratio > max_unsupported:
        reasons.append(f"unsupported claim ratio {u_ratio:.2f} exceeds {max_unsupported:.2f}")
    if injection_detected:
        reasons.append("prompt injection was detected in the retrieved documents")

    abstain_inputs = AbstentionInputs(
        retrieved=list(passages),
        quote_match_ratio=q_ratio,
        unresolvable_citation=bool(parsed.problems),
        unsupported_claim_ratio=u_ratio,
        injection_detected=injection_detected,
        answer_has_screening_marker=is_redaction_marker(answer),
        draft_answer=answer,
        min_quote_ratio=min_quote_ratio,
        max_unsupported_ratio=max_unsupported,
    )
    abstain, policy_reasons = should_abstain(abstain_inputs)
    for reason in policy_reasons:
        if reason not in reasons:
            reasons.append(reason)

    result = ValidationResult(
        passed=not abstain,
        citation_parse_ok=not parsed.problems,
        quote_match_ratio=round(q_ratio, 4),
        unsupported_claim_ratio=round(u_ratio, 4),
        injection_detected=injection_detected,
        reasons=reasons,
        support_method_counts=support.counts,
        sentence_support=[
            {"sentence": sentence.strip(), "method": method}
            for sentence, method in zip(
                (s for s in split_sentences(answer) if not _is_hedge(s)),
                support.methods,
                strict=True,
            )
        ],
    )
    return parsed.citations, result


__all__ = [
    "ABSTENTION_MESSAGE",
    "ClaimSupportDetail",
    "CitationParseResult",
    "MarkerRef",
    "QuoteMatch",
    "SupportMethod",
    "claim_support",
    "claim_support_detailed",
    "extract_quote",
    "normalize_ws",
    "parse_citations",
    "parse_markers",
    "quote_match_ratio",
    "quote_verification_counts",
    "split_sentences",
    "validate_answer",
    "verify_quote",
]
