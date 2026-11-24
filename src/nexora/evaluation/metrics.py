"""Pure evaluation metrics over golden cases and graph responses.

Every function in this module is deterministic and I/O-free: inputs are plain
lists/dicts/Pydantic models, outputs are floats in ``[0, 1]`` (or ``None`` when
the metric is undefined).  ``None`` is deliberately *not* collapsed to ``0.0``:
an empty ground-truth set or an unavailable trace must not masquerade as a bad
score.  :func:`aggregate` skips ``None`` values and reports an ``n_<metric>``
count for each metric so a reviewer can see how many cases actually contributed.

Formulas (``i`` is zero-based, rank ``r = i + 1``):

* recall@k ``= |relevant ∩ retrieved[:k]| / |relevant|``
* MRR ``= 1 / rank`` of the first retrieved relevant chunk, else ``0``
* nDCG@k ``= DCG@k / IDCG@k``, gain ``1 / log2(r + 1) = 1 / log2(i + 2)``
* citation precision ``= |cited ∩ relevant_chunks| / |cited|``
* citation recall ``= |cited_files ∩ must_cite_files| / |must_cite_files|``
* faithfulness ``= ValidationResult.quote_match_ratio``
* answer similarity ``= 0.75 * unigram-F1 + 0.25 * bigram-F1`` over lowercase
  content tokens (stopwords removed).  **This is a lexical proxy, not semantic
  truth**: a paraphrase with different words scores low even when correct.
* answer containment ``= |expected_tokens ∩ actual_tokens| / |expected_tokens|``
  (one-directional, stopwords removed): did the answer cover the required facts?
* semantic similarity ``= max(0, cosine(bge(expected), bge(actual)))`` with a
  caller-supplied embedder; ``None`` when an input is empty or embedding fails.
* numeric agreement: a conservative number/date sanity check (see
  :func:`numeric_agreement`), never a proof of factual correctness.

The lexical metrics are retained unchanged for comparability with older runs.
The three added metrics are **diagnostic**: they do not change the pass verdict.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

#: Lexical proxy threshold used by :func:`per_case_report` for an answer to pass.
ANSWER_SIMILARITY_THRESHOLD = 0.5
#: Minimum verified-quote ratio for a grounded answer to pass.
FAITHFULNESS_THRESHOLD = 0.5

#: Metrics reported for every case and averaged by :func:`aggregate`.
METRIC_NAMES: tuple[str, ...] = (
    "recall@k",
    "mrr",
    "ndcg@k",
    "citation_precision",
    "citation_recall",
    "faithfulness",
    "answer_similarity",
    "abstention_correct",
    "answer_contains_expected",
    # Added diagnostics (do not affect the verdict); kept last for comparability.
    "semantic_similarity",
    "answer_containment",
    "numeric_agreement",
)

_TOKEN_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)?", re.UNICODE)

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
        "about",
        "please",
        "tell",
        "me",
        "give",
        "find",
        "show",
    }
)


def _clamp(value: float) -> float:
    """Clamp a finite float into ``[0, 1]``; non-finite values become ``0.0``."""
    result = float(value)
    if not math.isfinite(result):
        return 0.0
    return min(1.0, max(0.0, result))


def _content_tokens(text: str) -> list[str]:
    """Lowercase content words: stopwords and single characters removed."""
    if not isinstance(text, str):
        return []
    normalized = unicodedata.normalize("NFKD", text).casefold()
    return [
        token
        for token in _TOKEN_RE.findall(normalized)
        if token not in _STOPWORDS and len(token) > 1
    ]


def _unigram_f1(expected: Sequence[str], actual: Sequence[str]) -> float:
    """Multiset token F1 (handles repeated words deterministically)."""
    if not expected or not actual:
        return 0.0
    left, right = Counter(expected), Counter(actual)
    overlap = sum((left & right).values())
    if not overlap:
        return 0.0
    precision = overlap / sum(right.values())
    recall = overlap / sum(left.values())
    return 2.0 * precision * recall / (precision + recall)


def _bigrams(tokens: Sequence[str]) -> list[str]:
    return [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]


def recall_at_k(
    retrieved_ids: Sequence[str] | None,
    relevant_ids: Sequence[str] | None,
    k: int,
) -> float | None:
    """``|relevant ∩ top-k retrieved| / |relevant|``; ``None`` if no ground truth.

    Duplicates in *relevant_ids* are collapsed (it is a set of relevant chunks);
    duplicates in *retrieved_ids* are kept because they occupy ranking slots.
    """
    relevant = set(relevant_ids or [])
    if not relevant:
        return None
    top = list(retrieved_ids or [])[: max(0, int(k))]
    return _clamp(len(set(top) & relevant) / len(relevant))


def mrr(
    retrieved_ids: Sequence[str] | None,
    relevant_ids: Sequence[str] | None,
) -> float | None:
    """Reciprocal rank of the first relevant retrieved chunk; ``None`` if empty.

    ``retrieved=[a,b,c]``, ``relevant=[b,d]`` gives ``1 / 2 = 0.5``.
    """
    relevant = set(relevant_ids or [])
    if not relevant:
        return None
    for rank, chunk_id in enumerate(retrieved_ids or [], start=1):
        if chunk_id in relevant:
            return _clamp(1.0 / rank)
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str] | None,
    relevant_ids: Sequence[str] | None,
    k: int,
) -> float | None:
    """Binary-gain nDCG@k; ``None`` if no ground truth.

    ``DCG = Σ rel_i / log2(i + 2)`` over the first ``k`` retrieved chunks and
    ``IDCG`` is the same sum over an ideal ranking of all relevant chunks.
    """
    relevant = set(relevant_ids or [])
    if not relevant:
        return None
    depth = max(0, int(k))
    if depth == 0:
        return 0.0
    dcg = sum(
        1.0 / math.log2(index + 2)
        for index, chunk_id in enumerate(list(retrieved_ids or [])[:depth])
        if chunk_id in relevant
    )
    idcg = sum(1.0 / math.log2(index + 2) for index in range(min(depth, len(relevant))))
    if idcg == 0.0:  # pragma: no cover - log2(i+2) >= 1 for all i >= 0
        return 0.0
    return _clamp(dcg / idcg)


def citation_precision(
    cited_chunk_ids: Sequence[str] | None,
    relevant_chunk_ids: Sequence[str] | None,
) -> float | None:
    """Fraction of emitted citations whose chunk is in the ground truth.

    ``None`` when the answer emitted no citations (precision is undefined).
    Duplicate citation markers for the same chunk are counted once.
    """
    cited = {value for value in (cited_chunk_ids or []) if value}
    if not cited:
        return None
    relevant = set(relevant_chunk_ids or [])
    return _clamp(len(cited & relevant) / len(cited))


def citation_recall(
    cited_doc_filenames: Sequence[str] | None,
    must_cite_filenames: Sequence[str] | None,
) -> float | None:
    """Fraction of required documents that the answer actually cited.

    ``None`` when there is no required document (recall is undefined).
    """
    required = set(must_cite_filenames or [])
    if not required:
        return None
    cited = set(cited_doc_filenames or [])
    return _clamp(len(cited & required) / len(required))


def faithfulness(validation: Any) -> float:
    """Verified-quote ratio from a ``ValidationResult`` (or a mapping).

    Missing or malformed validation data scores ``0.0``; the value is clamped
    into ``[0, 1]``.  This mirrors the graph's own quote verification rather
    than asking an LLM to judge factuality.
    """
    if validation is None:
        return 0.0
    if isinstance(validation, Mapping):
        value = validation.get("quote_match_ratio", 0.0)
    else:
        value = getattr(validation, "quote_match_ratio", 0.0)
    try:
        return _clamp(float(value))
    except (TypeError, ValueError):
        return 0.0


def answer_similarity(expected: str, actual: str) -> float:
    """Deterministic **lexical** similarity in ``[0, 1]`` (not semantic truth).

    ``0.75 * unigram-F1 + 0.25 * bigram-F1`` after NFKD casefolding, stopword
    removal and punctuation tokenization.  If neither string has a bigram, the
    bigram term falls back to the unigram F1 so a one-word answer can still
    score ``1.0``.  Two empty/stopword-only strings score ``0.0``.
    """
    expected_tokens = _content_tokens(expected)
    actual_tokens = _content_tokens(actual)
    unigram = _unigram_f1(expected_tokens, actual_tokens)
    expected_bigrams = _bigrams(expected_tokens)
    actual_bigrams = _bigrams(actual_tokens)
    bigram = (
        _unigram_f1(expected_bigrams, actual_bigrams)
        if expected_bigrams or actual_bigrams
        else unigram
    )
    return _clamp(0.75 * unigram + 0.25 * bigram)


def answer_contains_expected(expected: str, actual: str) -> bool:
    """True when the answer literally contains the expected answer or its words.

    Comparison is case/whitespace-insensitive.  As a fallback for added
    punctuation or reordered clauses, every content token of *expected* must be
    present in *actual* with at least the same multiplicity.  Stopword-only
    expectations are compared as raw normalized substrings.
    """
    left = " ".join(str(expected or "").casefold().split())
    right = " ".join(str(actual or "").casefold().split())
    if not left:
        return True
    if left in right:
        return True
    expected_tokens = _content_tokens(expected)
    if not expected_tokens:
        return False
    return not Counter(expected_tokens) - Counter(_content_tokens(actual))


def _has_text(value: Any) -> bool:
    """True for a non-empty (after stripping) string."""
    return isinstance(value, str) and bool(value.strip())


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine of two equal-length vectors; ``0.0`` for empty or degenerate ones."""
    if not left or len(left) != len(right):
        return 0.0
    dot = math.fsum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(math.fsum(value * value for value in left))
    right_norm = math.sqrt(math.fsum(value * value for value in right))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return _clamp(dot / (left_norm * right_norm))


def _semantic_one(
    expected: Any,
    actual: Any,
    embedder: Any,
    cache: dict[str, list[float]] | None,
) -> float | None:
    """Shared implementation for the scalar and batch semantic functions."""
    if not _has_text(expected) or not _has_text(actual):
        return None
    embed_query = getattr(embedder, "embed_query", None)
    if not callable(embed_query):
        return None

    def vector(text: str) -> list[float]:
        if cache is not None and text in cache:
            return cache[text]
        raw = embed_query(text)
        result = [float(value) for value in raw]
        if cache is not None:
            cache[text] = result
        return result

    try:
        return _clamp(_cosine(vector(expected), vector(actual)))
    except Exception:  # noqa: BLE001 - an unavailable embedder is not a case failure
        return None


def semantic_answer_similarity(expected: str, actual: str, embedder: Any) -> float | None:
    """Cosine similarity of the two answers in the supplied embedder's space.

    ``max(0, cos)`` is clamped into ``[0, 1]``: negative cosine is reported as
    ``0.0``.  Returns ``None`` when either answer is empty/whitespace, when the
    embedder has no ``embed_query(text) -> list[float]`` method, or when it
    raises.  A caller-supplied object (including a deterministic test fake) is
    always accepted; the runner passes its already-built embedder so no second
    model instance is constructed.
    """
    return _semantic_one(expected, actual, embedder, None)


def semantic_answer_similarity_batch(
    pairs: Iterable[tuple[str, str]], embedder: Any
) -> list[float | None]:
    """Semantic similarity for many ``(expected, actual)`` pairs.

    Equivalent to calling :func:`semantic_answer_similarity` for each pair, but
    identical texts inside the batch are embedded once.  The caller owns the
    embedder (hence one model load), and each result follows the same ``None``
    rule as the scalar function.
    """
    cache: dict[str, list[float]] = {}
    results: list[float | None] = []
    for pair in pairs:
        try:
            expected, actual = pair
        except (TypeError, ValueError):  # malformed pair is unscoreable
            results.append(None)
            continue
        results.append(_semantic_one(expected, actual, embedder, cache))
    return results


def answer_containment(expected: str, actual: str) -> float:
    """One-directional content-token containment in ``[0, 1]``.

    ``|expected_tokens ∩ actual_tokens| / |expected_tokens|`` after the same
    NFKD casefolding, stopword removal and tokenization as
    :func:`answer_similarity`.  Intersection is a multiset intersection, so a
    repeated required token must be present repeatedly.  Unlike token-F1 it
    does not penalise extra words in a verbose but complete answer.  Returns
    ``0.0`` when the expected answer has no content tokens.
    """
    expected_tokens = _content_tokens(expected)
    if not expected_tokens:
        return 0.0
    actual_counts = Counter(_content_tokens(actual))
    expected_counts = Counter(expected_tokens)
    overlap = sum(min(count, actual_counts[token]) for token, count in expected_counts.items())
    return _clamp(overlap / len(expected_tokens))


# Units recognised as a "same context" by :func:`numeric_agreement`.  Singular
# and plural spellings are folded to one canonical unit.
_NUMERIC_UNITS = {
    "day": "days",
    "days": "days",
    "hour": "hours",
    "hours": "hours",
    "hr": "hours",
    "hrs": "hours",
    "minute": "minutes",
    "minutes": "minutes",
    "min": "minutes",
    "mins": "minutes",
    "week": "weeks",
    "weeks": "weeks",
    "month": "months",
    "months": "months",
    "year": "years",
    "years": "years",
    "gb": "gb",
    "mb": "mb",
    "tb": "tb",
    "kb": "kb",
    "seat": "seats",
    "seats": "seats",
    "user": "users",
    "users": "users",
    "person": "people",
    "people": "people",
}
_MONTHS = frozenset(
    {
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    }
)
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
# ``\b`` prevents alphanumerics such as ``P1`` or ``c0003`` from being split
# into a bogus number, which would otherwise look like a contradicting value.
_WORD_RE_NUMERIC = re.compile(r"\b\d+(?:\.\d+)?\b|[^\W\d_]\w*|%", re.UNICODE)
_CITATION_RE = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")
_OPAQUE_ID_RE = re.compile(r"\b[a-z]+\d{3,}\b")


def _numeric_facts(text: Any) -> frozenset[tuple[str, str]]:
    """Extract ``(canonical_number, unit)`` pairs from one answer.

    Citation markers such as ``[1,2]`` and chunk ids such as ``c0003`` are
    dropped so they cannot masquerade as facts.  A unit is the canonicalised
    noun within three tokens after the number (``30 calendar days`` -> days),
    ``percent`` for ``%``/``percent``, and ``month:<name>`` for a day number
    adjacent to a month name.  A number with no recognised unit gets ``""``.
    """
    if not isinstance(text, str):
        return frozenset()
    cleaned = _OPAQUE_ID_RE.sub(" ", _CITATION_RE.sub(" ", text.casefold()))
    words = _WORD_RE_NUMERIC.findall(cleaned)
    facts: set[tuple[str, str]] = set()
    for index, word in enumerate(words):
        if word in _MONTHS:
            neighbours = words[max(0, index - 3) : index] + words[index + 1 : index + 4]
            for candidate in neighbours:
                if _NUMBER_RE.fullmatch(candidate):
                    value = format(float(candidate), ".10g")
                    facts.add((value, f"month:{word}"))
                    break
            continue
        if not _NUMBER_RE.fullmatch(word):
            continue
        value = format(float(word), ".10g")
        following = words[index + 1 : index + 4]
        unit = ""
        if following and following[0] in {"%", "percent", "per"}:
            unit = "percent"
        else:
            for candidate in following:
                if candidate in _NUMERIC_UNITS:
                    unit = _NUMERIC_UNITS[candidate]
                    break
        facts.add((value, unit))
    return frozenset(facts)


def numeric_agreement(expected: str, actual: str) -> bool | None:
    """Conservative numeric/date sanity check; ``None`` if *expected* has none.

    Rule (deliberately simple and documented, not a proof of factuality):

    1. Extract ``(number, unit)`` facts from both answers (integers, decimals,
       percentages, and month name + day number as ``month:<name>``).
    2. Return ``False`` if the answer asserts a number that contradicts an
       expected number **in the same unit context** (``30 days`` vs
       ``90 days``; ``June 5`` vs ``June 6`` or ``July 5``).
    3. Otherwise return ``True`` only if every expected fact appears in the
       answer; a missing expected number is a disagreement.
    4. Return ``None`` when the expected answer has no numeric facts.

    Extra facts with a different unit (e.g. a correctly quoted ``50 GB`` next
    to the expected ``400 days``) are not contradictions.  This is a sanity
    check, so a verbose answer that also mentions a different number in the
    same unit will be flagged even when its central fact is right.
    """
    expected_facts = _numeric_facts(expected)
    if not expected_facts:
        return None
    actual_facts = _numeric_facts(actual)
    for value, unit in actual_facts:
        if unit.startswith("month:"):
            for expected_value, expected_unit in expected_facts:
                if not expected_unit.startswith("month:"):
                    continue
                if (value == expected_value and unit != expected_unit) or (
                    unit == expected_unit and value != expected_value
                ):
                    return False
        elif unit:
            expected_values = {
                expected_value
                for expected_value, expected_unit in expected_facts
                if expected_unit == unit
            }
            if expected_values and value not in expected_values:
                return False
    return expected_facts <= actual_facts


def abstention_correct(expected_abstain: bool, actual_abstained: bool) -> bool:
    """True when the observed abstention decision matches the golden label."""
    return bool(expected_abstain) == bool(actual_abstained)


def _mean(skipping_none: Iterable[Any]) -> float | None:
    values = [float(value) for value in skipping_none if value is not None]
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _nearest_rank_percentile(values: Sequence[float], quantile: float) -> float:
    """Nearest-rank percentile: deterministic and numpy-free (matches storage)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(quantile * len(ordered)) - 1))
    return round(float(ordered[index]), 4)


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean of every metric, skipping ``None``, plus counts and latencies.

    ``n_<metric>`` records how many rows supplied a non-``None`` value.  The
    ``abstention_accuracy`` entry is the mean of the per-case
    ``abstention_correct`` booleans.  All floats are rounded to 4 decimals;
    metrics with no contributing rows remain ``None``.  ``latency_p50_ms`` and
    ``latency_p95_ms`` use nearest-rank percentiles over available latencies.
    """
    result: dict[str, Any] = {}
    for name in METRIC_NAMES:
        present = [row.get(name) for row in rows if row.get(name) is not None]
        result[name] = _mean(present)
        result[f"n_{name}"] = len(present)
    result["abstention_accuracy"] = result["abstention_correct"]
    result["n_abstention_accuracy"] = result["n_abstention_correct"]
    # Friendly aliases for the two metrics whose names contain '@'.
    result["n_recall_at_k"] = result["n_recall@k"]
    result["n_ndcg_at_k"] = result["n_ndcg@k"]

    result["cases"] = len(rows)
    result["answered"] = sum(
        1 for row in rows if not row.get("error") and not bool(row.get("abstained", False))
    )
    result["abstained"] = sum(1 for row in rows if bool(row.get("abstained", False)))
    result["errors"] = sum(1 for row in rows if bool(row.get("error")))
    latencies = [float(row["latency_ms"]) for row in rows if row.get("latency_ms") is not None]
    result["latency_p50_ms"] = _nearest_rank_percentile(latencies, 0.50)
    result["latency_p95_ms"] = _nearest_rank_percentile(latencies, 0.95)
    return result


def _field(value: Any, name: str, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _per_case_metric(row: dict[str, Any], name: str, value: Any) -> None:
    row[name] = round(value, 4) if isinstance(value, float) else value


def per_case_report(
    case: Any, result: Mapping[str, Any], *, embedder: Any = None
) -> dict[str, Any]:
    """Build one diagnostic row with every metric, verdict and evidence.

    *case* is a ``GoldenCase`` (or mapping with the same fields).  *result* is a
    mapping with ``response`` (a ``QueryResponse`` or mapping), optional
    ``retrieved_chunk_ids`` (``None`` when the trace did not persist them),
    ``latency_ms`` and ``error``.

    Retrieval metrics are ``None`` when the retrieved ranking is unavailable;
    answer-level metrics are still computed.  An errored case has
    ``abstention_correct = None`` so the aggregate does not credit a decision
    that was never made.  The verdict uses abstention correctness first, then
    answer similarity, verified quotes and required citation coverage; it never
    depends on unavailable retrieval metrics.

    *embedder* is the caller's already-built embedder (optional).  When it is
    absent or unusable, ``semantic_similarity`` is ``None`` (``n = 0`` in the
    aggregate) and the rest of the report is unchanged.  The three added
    metrics are diagnostic: verdicts still depend only on the original checks.
    """
    result = dict(result)
    error = result.get("error")
    response = result.get("response")
    retrieved = result.get("retrieved_chunk_ids")
    if retrieved is not None:
        retrieved = list(retrieved)

    answer = _field(response, "answer", "") or ""
    abstained = bool(_field(response, "abstained", False))
    citations = list(_field(response, "citations", []) or [])
    cited_chunk_ids = [
        value for value in (_field(citation, "chunk_id") for citation in citations) if value
    ]
    cited_filenames = [
        value for value in (_field(citation, "filename") for citation in citations) if value
    ]
    validation = _field(response, "validation", None)
    relevant_chunks = list(_field(case, "relevant_chunk_ids", []) or [])
    must_cite_filenames = list(_field(case, "must_cite_filenames", []) or [])
    expected_answer = _field(case, "expected_answer", "") or ""
    expected_abstain = bool(_field(case, "expected_abstain", False))

    recall = recall_at_k(retrieved, relevant_chunks, 6) if retrieved is not None else None
    reciprocal_rank = mrr(retrieved, relevant_chunks) if retrieved is not None else None
    ndcg = ndcg_at_k(retrieved, relevant_chunks, 6) if retrieved is not None else None
    precision = citation_precision(cited_chunk_ids, relevant_chunks)
    cite_recall = citation_recall(cited_filenames, must_cite_filenames)
    faithful = faithfulness(validation)
    similarity = answer_similarity(expected_answer, answer)
    contained = answer_contains_expected(expected_answer, answer)
    semantic = semantic_answer_similarity(expected_answer, answer, embedder)
    containment = answer_containment(expected_answer, answer)
    numeric_ok = numeric_agreement(expected_answer, answer)
    abstain_ok = abstention_correct(expected_abstain, abstained)

    row: dict[str, Any] = {
        "id": _field(case, "id", ""),
        "query": _field(case, "query", ""),
        "difficulty": _field(case, "difficulty", ""),
        "tags": list(_field(case, "tags", []) or []),
        "expected_answer": expected_answer,
        "answer": answer,
        "expected_abstain": expected_abstain,
        "abstained": abstained,
        "error": str(error) if error else None,
        "retrieved_chunk_ids": retrieved,
        "cited_chunk_ids": cited_chunk_ids,
        "cited_filenames": cited_filenames,
        "must_cite_filenames": must_cite_filenames,
        "latency_ms": round(float(result.get("latency_ms") or 0.0), 4),
    }
    values: dict[str, Any] = {
        "recall@k": recall,
        "mrr": reciprocal_rank,
        "ndcg@k": ndcg,
        "citation_precision": precision,
        "citation_recall": cite_recall,
        "faithfulness": faithful,
        "answer_similarity": similarity,
        "abstention_correct": abstain_ok,
        "answer_contains_expected": contained,
        "semantic_similarity": semantic,
        "answer_containment": containment,
        "numeric_agreement": numeric_ok,
    }
    if error:
        # An exception produced no decision: do not credit abstention accuracy.
        values["abstention_correct"] = None
    for name, value in values.items():
        _per_case_metric(row, name, value)

    checks: dict[str, bool] = {}
    if error:
        passed = False
        reason = f"error: {error}"
    elif expected_abstain:
        checks["abstention"] = abstain_ok
        passed = abstain_ok
        reason = "correctly abstained" if passed else "expected abstention but answered"
    elif abstained:
        checks["abstention"] = False
        passed = False
        reason = "unexpected abstention on an answerable case"
    else:
        checks["abstention"] = True
        checks["answer_similarity"] = similarity >= ANSWER_SIMILARITY_THRESHOLD
        checks["faithfulness"] = faithful >= FAITHFULNESS_THRESHOLD
        if cite_recall is not None:
            checks["citation_recall"] = cite_recall >= 0.9999
        failed = [name for name, ok in checks.items() if not ok]
        passed = not failed
        if passed:
            reason = "answer, quotes and required citations satisfy thresholds"
        else:
            details: list[str] = []
            if not checks["answer_similarity"]:
                details.append(
                    f"low answer similarity ({similarity:.4f} < {ANSWER_SIMILARITY_THRESHOLD:.2f})"
                )
            if not checks["faithfulness"]:
                details.append(
                    f"low quote-match ratio ({faithful:.4f} < {FAITHFULNESS_THRESHOLD:.2f})"
                )
            if not checks.get("citation_recall", True):
                details.append(f"missing required citations ({cite_recall:.4f} < 1.00)")
            reason = "; ".join(details) or "answer failed checks"
    row["checks"] = checks
    row["pass"] = passed
    row["reason"] = reason
    row["retrieval_metrics_available"] = retrieved is not None
    return row


__all__ = [
    "ANSWER_SIMILARITY_THRESHOLD",
    "FAITHFULNESS_THRESHOLD",
    "METRIC_NAMES",
    "abstention_correct",
    "aggregate",
    "answer_containment",
    "answer_contains_expected",
    "answer_similarity",
    "citation_precision",
    "citation_recall",
    "faithfulness",
    "mrr",
    "ndcg_at_k",
    "numeric_agreement",
    "per_case_report",
    "recall_at_k",
    "semantic_answer_similarity",
    "semantic_answer_similarity_batch",
]
