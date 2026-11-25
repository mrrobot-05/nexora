"""Abstention policy and confidence heuristic.

This module deliberately depends only on plain values, never on
``GraphState``: the graph passes an :class:`AbstentionInputs` (or any
state-like mapping/object) so the rules stay pure and cheap to test.

Thresholds follow §6 of ``docs/ARCHITECTURE.md``:

* relevance floor 0.15 — retrieval grades below this are noise, not evidence;
* quote match ratio 0.5 — at least half of the cited quotes must be supported;
* unsupported claim ratio 0.3 — a minority of unsupported prose may survive
  framing, but one unsupported claim in three means the answer is not grounded;
* confidence is capped at 0.95 — a heuristic must never claim certainty.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any

from nexora.validation.injection import SCREENING_MARKER_REASON

RELEVANCE_FLOOR = 0.15
MIN_QUOTE_RATIO = 0.5
MAX_UNSUPPORTED_RATIO = 0.3
MAX_CONFIDENCE = 0.95


@dataclass
class AbstentionInputs:
    """Small, graph-independent snapshot used by :func:`should_abstain`."""

    retrieved: list[Any] = field(default_factory=list)
    relevance_scores: dict[str, float] = field(default_factory=dict)
    quote_match_ratio: float = 0.0
    unresolvable_citation: bool = False
    unsupported_claim_ratio: float = 0.0
    injection_detected: bool = False
    #: An internal screening marker copied into the answer makes the claim
    #: unverifiable; detected once with validation.injection.is_redaction_marker.
    answer_has_screening_marker: bool = False
    error: str | None = None
    draft_answer: str | None = None
    relevance_floor: float = RELEVANCE_FLOOR
    min_quote_ratio: float = MIN_QUOTE_RATIO
    max_unsupported_ratio: float = MAX_UNSUPPORTED_RATIO


def _value(state_like: Any, name: str, default: Any) -> Any:
    """Read a field from a mapping, dataclass or arbitrary state-like object."""
    if isinstance(state_like, Mapping):
        return state_like.get(name, default)
    return getattr(state_like, name, default)


def _clamp(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, value))


def should_abstain(state_like: Any) -> tuple[bool, list[str]]:
    """Apply the §6 abstention rules to a state-like object.

    Returns ``(True, reasons)`` when *any* terminal abstention condition is
    met, otherwise ``(False, [])``. Missing relevance scores are treated as
    "not proven irrelevant" so callers that do not grade can still use the
    function; an empty score mapping with no passages is covered by the first
    rule anyway.
    """
    reasons: list[str] = []

    retrieved = _value(state_like, "retrieved", []) or []
    scores = _value(state_like, "relevance_scores", {}) or {}
    floor = float(_value(state_like, "relevance_floor", RELEVANCE_FLOOR))
    min_quote = float(_value(state_like, "min_quote_ratio", MIN_QUOTE_RATIO))
    max_unsupported = float(_value(state_like, "max_unsupported_ratio", MAX_UNSUPPORTED_RATIO))

    if not retrieved:
        reasons.append("no retrieved chunks")

    numeric_scores = [
        float(score)
        for score in scores.values()
        if isinstance(score, (int, float)) and math.isfinite(float(score))
    ]
    if numeric_scores and all(score < floor for score in numeric_scores):
        reasons.append(f"all relevance scores are below the {floor:.2f} floor")

    quote_ratio = float(_value(state_like, "quote_match_ratio", 0.0) or 0.0)
    if quote_ratio < min_quote:
        reasons.append(f"quote match ratio {quote_ratio:.2f} is below {min_quote:.2f}")

    if bool(_value(state_like, "unresolvable_citation", False)):
        reasons.append("a citation could not be resolved to a retrieved chunk")

    unsupported = float(_value(state_like, "unsupported_claim_ratio", 0.0) or 0.0)
    if unsupported > max_unsupported:
        reasons.append(f"unsupported claim ratio {unsupported:.2f} exceeds {max_unsupported:.2f}")

    if bool(_value(state_like, "injection_detected", False)):
        reasons.append("prompt injection detected in untrusted document text")
    if bool(_value(state_like, "answer_has_screening_marker", False)):
        reasons.append(SCREENING_MARKER_REASON)

    error = _value(state_like, "error", None)
    draft = _value(state_like, "draft_answer", None)
    if error and not draft:
        reasons.append("an error occurred and no draft answer was produced")
    # Deferred import: citations -> policy -> refusal must stay acyclic at
    # module import time; refusal is deliberately independent of both.
    from nexora.validation.refusal import is_refusal

    if is_refusal(draft if isinstance(draft, str) else None):
        reasons.append("the model emitted a refusal instead of an answer")

    return bool(reasons), reasons


def confidence_score(
    relevance_scores: Mapping[str, float] | Collection[float],
    quote_match_ratio: float,
    cited_chunk_ids: Collection[str],
    retrieved_chunk_ids: Collection[str],
    unsupported_claim_ratio: float,
    *,
    top_k: int | None = None,
) -> tuple[float, dict[str, float]]:
    """Combine retrieval and validation signals into an honest confidence.

    Components (all in ``[0, 1]``):

    ``relevance``
        mean of the best ``top_k`` relevance grades (all grades by default);
    ``quote_match``
        fraction of cited quotes verified against their own chunk;
    ``citation_coverage``
        fraction of retrieved chunks that were actually cited;
    ``claim_support``
        ``1 - unsupported_claim_ratio``.

    The final score is a weighted sum of those components scaled by
    :data:`MAX_CONFIDENCE` (weights 0.30 / 0.30 / 0.20 / 0.20). Every component
    is monotonic in its input, so the aggregate is too. No heuristic returns
    more than 0.95: residual uncertainty is unavoidable with an LLM.
    """
    scores = (
        list(relevance_scores.values())
        if isinstance(relevance_scores, Mapping)
        else list(relevance_scores)
    )
    usable = [float(score) for score in scores if math.isfinite(float(score))]
    if top_k is not None and top_k >= 0:
        usable = sorted(usable, reverse=True)[:top_k]
    relevance = _clamp(sum(usable) / len(usable)) if usable else 0.0
    quote = _clamp(float(quote_match_ratio))
    retrieved = set(retrieved_chunk_ids)
    cited = set(cited_chunk_ids)
    coverage = len(cited & retrieved) / len(retrieved) if retrieved else 0.0
    support = _clamp(1.0 - float(unsupported_claim_ratio))

    components = {
        "relevance": round(relevance, 4),
        "quote_match": round(quote, 4),
        "citation_coverage": round(_clamp(coverage), 4),
        "claim_support": round(support, 4),
    }
    confidence = MAX_CONFIDENCE * (
        0.30 * relevance + 0.30 * quote + 0.20 * coverage + 0.20 * support
    )
    return round(min(MAX_CONFIDENCE, confidence), 4), components


__all__ = [
    "MAX_CONFIDENCE",
    "MAX_UNSUPPORTED_RATIO",
    "MIN_QUOTE_RATIO",
    "RELEVANCE_FLOOR",
    "AbstentionInputs",
    "confidence_score",
    "should_abstain",
]
