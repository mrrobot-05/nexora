"""Async workflow nodes for the agentic RAG graph.

Each public node is an async callable ``(GraphState) -> dict`` returning a
*partial* state dict; the caller's state is never mutated.  Nodes are wrapped
with :func:`nexora.observability.tracing.timed_node` at construction time plus a
small adapter that re-merges node-specific telemetry (token counts, provider,
decision flags) into ``state["metrics"]`` — ``timed_node`` otherwise replaces
that mapping with its own timing entry.

Recovery is the default posture: retriever and provider failures are recorded in
``state["error"]`` and turned into a terminal abstention by the routing edges.
Only a malformed request raises :class:`ValidationError`.
"""

from __future__ import annotations

import inspect
import math
import re
import unicodedata
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import asdict
from typing import Any

from nexora.config import Settings
from nexora.core.errors import NexoraError, ValidationError
from nexora.core.ids import new_trace_id
from nexora.core.logging import set_request_id
from nexora.ingestion.chunking import count_tokens
from nexora.llm.base import LLMResponse
from nexora.models import (
    AnswerPayload,
    QueryRequest,
    RetrievedChunk,
    ValidationResult,
)
from nexora.observability.tracing import timed_node
from nexora.validation.citations import ABSTENTION_MESSAGE, validate_answer
from nexora.validation.injection import (
    FAIL_CLOSED_FINDINGS,
    SCREENING_MARKER_REASON,
    is_redaction_marker,
    is_suspicious,
    redact_findings,
    reported_findings,
    scan,
    strip_redaction_markers,
)
from nexora.validation.policy import confidence_score

from .prompts import (
    DEFAULT_CONTEXT_TOKEN_BUDGET,
    build_answer_prompt,
    build_grade_prompt,
    build_repair_prompt,
    build_rewrite_prompt,
    render_context,
)

#: Node-local telemetry merged into the ``metrics`` channel after ``timed_node``.
_EXTRA_METRICS: ContextVar[dict[str, Any] | None] = ContextVar(
    "nexora_graph_extra_metrics", default=None
)

_MARKER_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# Some providers emit adjacent quoted citations on one line ("... ." [2] "...").
# ``extract_quote`` needs a sentence/line boundary after each quote to isolate
# the supporting span, so add one without changing any of the answer's words.
_QUOTE_BOUNDARY_RE = re.compile(r'(?<=[.!?])"\s+(?=\[\d+\])')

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
_TOKEN_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)?", re.UNICODE)

#: Matcher used by the offline provider's abstention sentinel.
_PROVIDER_ABSTENTION = {
    ABSTENTION_MESSAGE,
    "I don't have enough reliable evidence to answer that.",
}

RELEVANCE_FLOOR = 0.45
_CORROBORATION_FLOOR = 0.30
_MAX_LLM_GRADE_WEIGHT = 0.5
#: A passage must retain at least this many non-marker characters to be usable.
MIN_USABLE_CHARS = 40


def _tokens(text: str) -> set[str]:
    """Lowercase content tokens (stopwords and single characters removed)."""
    normalized = unicodedata.normalize("NFKD", text).casefold()
    return {
        token
        for token in _TOKEN_RE.findall(normalized)
        if token not in _STOPWORDS and len(token) > 1
    }


def _section_match(query: str, passage: RetrievedChunk) -> bool:
    """True when a query term matches the passage section or filename."""
    title = f"{passage.section or ''} {passage.filename}".casefold()
    for token in _tokens(query):
        if len(token) >= 4 and (
            token in title or any(len(t) >= 4 and t in token for t in _tokens(title))
        ):
            return True
    return False


def _normalized_answer(text: str) -> str:
    """Normalize a draft: abstention spelling plus citation line boundaries."""
    cleaned = text.strip().strip("\"' \t\r\n")
    if cleaned in _PROVIDER_ABSTENTION:
        return ABSTENTION_MESSAGE
    return _QUOTE_BOUNDARY_RE.sub('"\n', text.strip())


def _injection_detected(state: Mapping[str, Any]) -> bool:
    """Read the injection flag from whichever state channel survived routing.

    Undeclared keys are dropped by LangGraph, so the flag is mirrored into
    ``validation.injection_detected`` and ``metrics['injection_detected']`` as
    well as being returned directly for isolated node calls.
    """
    if state.get("injection_detected"):
        return True
    validation = state.get("validation")
    if validation is not None and getattr(validation, "injection_detected", False):
        return True
    return bool((state.get("metrics") or {}).get("injection_detected"))


def _unmitigated_injection(state: Mapping[str, Any]) -> bool:
    """True only for injection that survived mitigation.

    ``injection_detected`` now means "detected and redacted" once
    :meth:`GraphNodes._screen_passages` rewrote every matched span. A flag alone
    is a diagnostic, not a reason to abort: only an unmitigated finding blocks
    generation and forces abstention. Query-level injection has no redaction
    channel and is therefore always unmitigated.
    """
    if not _injection_detected(state):
        return False
    if state.get("injection_mitigated"):
        return False
    return not (state.get("quarantined") or [])


def _evidence_sufficient(state: Mapping[str, Any]) -> bool:
    """Read the grade decision from the metrics channel (LangGraph-safe)."""
    if "evidence_sufficient" in state:
        return bool(state["evidence_sufficient"])
    return bool((state.get("metrics") or {}).get("evidence_sufficient"))


def _llm_metrics(response: LLMResponse, operation: str) -> dict[str, Any]:
    return {
        operation: {
            "provider": response.provider,
            "model": response.model,
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "latency_ms": response.latency_ms,
            "cached": response.cached,
        }
    }


class GraphNodes:
    """Dependency-injected node bundle used to compile the workflow.

    ``retriever`` exposes ``retrieve(query, *, top_k, doc_ids, return_candidates)``;
    ``router`` exposes ``complete``/``complete_json``; ``repo`` is the SQLite
    repository (kept for provenance checks and future diagnostics).
    """

    def __init__(
        self,
        retriever: Any,
        router: Any,
        repo: Any,
        settings: Settings,
        trace_store: Any = None,
    ) -> None:
        self.retriever = retriever
        self.router = router
        self.repo = repo
        self.settings = settings
        self.trace_store = trace_store
        # ``timed_node`` is written for plain ``(state)`` functions, so bind the
        # methods first and then wrap the bound callables.
        self.parse_query = self._bind("parse_query", self._parse_query)
        self.retrieve = self._bind("retrieve", self._retrieve)
        self.screen_passages = self._bind("screen_passages", self._screen_passages)
        self.grade = self._bind("grade", self._grade)
        self.rewrite = self._bind("rewrite", self._rewrite)
        self.build_context = self._bind("build_context", self._build_context)
        self.generate = self._bind("generate", self._generate)
        self.validate_citations = self._bind("validate_citations", self._validate_citations)
        self.repair = self._bind("repair", self._repair)
        self.abstain = self._bind("abstain", self._abstain)
        self.finalize = self._bind("finalize", self._finalize)

    # -- instrumentation helpers ------------------------------------------

    @staticmethod
    def _bind(name: str, fn: Any) -> Any:
        timed = timed_node(name)(fn)

        async def bound(state: dict[str, Any]) -> dict[str, Any]:
            token = _EXTRA_METRICS.set({})
            try:
                output = await timed(state)
                extra = dict(_EXTRA_METRICS.get() or {})
            finally:
                _EXTRA_METRICS.reset(token)
            if extra:
                output["metrics"] = {**(output.get("metrics") or {}), **extra}
            return output

        bound.__name__ = fn.__name__
        bound.__doc__ = fn.__doc__
        return bound

    @staticmethod
    def _metric(key: str, value: Any) -> None:
        current = _EXTRA_METRICS.get()
        if current is None:
            current = {}
            _EXTRA_METRICS.set(current)
        current[key] = value

    @property
    def _context_budget(self) -> int:
        return int(getattr(self.settings, "context_token_budget", DEFAULT_CONTEXT_TOKEN_BUDGET))

    # -- nodes -------------------------------------------------------------

    async def _parse_query(self, state: dict[str, Any]) -> dict[str, Any]:
        """Normalize and validate the request; bind trace context."""
        request: QueryRequest | None = state.get("request")
        if request is None:
            raise ValidationError("a QueryRequest is required to start the graph")
        raw = request.query
        if not isinstance(raw, str):
            raise ValidationError("query must be a string")
        normalized = " ".join(unicodedata.normalize("NFKC", raw).split())
        # Collapse repeated trailing question-mark noise while keeping one '?'.
        normalized = re.sub(r"(?:\s*\?)+\s*$", "?", normalized).strip()
        if not 1 <= len(normalized) <= 4000:
            raise ValidationError(
                "query length must be between 1 and 4000 characters",
                details={"length": len(normalized)},
            )
        trace_id = str(state.get("trace_id") or new_trace_id())
        set_request_id(trace_id)

        findings = scan(normalized)
        suspicious = is_suspicious(findings, "medium")
        # Redact the query at parse time. Every downstream prompt (retrieval,
        # grade, rewrite, answer, repair) reads this redacted query; only the
        # original request retained in state keeps the raw text for tracing.
        redacted_query, _ = redact_findings(normalized, findings)
        self._metric("query_injection_findings", len(findings))
        self._metric("query_injection_detected", suspicious)
        self._metric("query_findings_reported", len(reported_findings(findings)))
        validation: ValidationResult | None = None
        if suspicious:
            validation = ValidationResult(
                passed=False,
                injection_detected=True,
                reasons=["the user query was blocked because it contained a prompt injection"],
            )
        result: dict[str, Any] = {
            "query": redacted_query,
            "query_blocked": suspicious,
            "doc_ids": list(request.doc_ids) if request.doc_ids is not None else None,
            "trace_id": trace_id,
            "rewritten_queries": [],
            "retrieval_loops": 0,
            "repair_loops": 0,
            "error": (
                "the user query was blocked because it contained a prompt injection"
                if suspicious
                else None
            ),
            "should_rewrite": False,
            "should_repair": False,
            "abstain": False,
            "injection_detected": suspicious,
        }
        if validation is not None:
            result["validation"] = validation
            self._metric("injection_detected", True)
        return result

    async def _retrieve(self, state: dict[str, Any]) -> dict[str, Any]:
        """Retrieve candidate evidence, tolerating retriever failures."""
        loops = int(state.get("retrieval_loops", 0)) + 1
        self._metric("retrieval_loop", loops)
        try:
            result = self.retriever.retrieve(
                state.get("query", ""),
                top_k=state["request"].top_k if state.get("request") else None,
                doc_ids=state.get("doc_ids"),
                return_candidates=True,
            )
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:
            self._metric("retrieval_error", f"{type(exc).__name__}: {exc}")
            return {
                "retrieved": [],
                "dense_candidates": [],
                "sparse_candidates": [],
                "retrieval_loops": loops,
                "error": f"retrieval failed: {exc}",
            }
        self._metric("retrieved_count", len(result.chunks))
        self._metric("retrieval_timings_ms", dict(result.timings_ms))
        return {
            "retrieved": list(result.chunks),
            "dense_candidates": list(result.dense_candidates),
            "sparse_candidates": list(result.sparse_candidates),
            "retrieval_loops": loops,
        }

    @staticmethod
    def _screen_field(value: str | None, fallback: str) -> str:
        """Redact one provenance field; a marker-only value becomes a fixed label.

        This is applied centrally in :meth:`_screen_passages`, so no prompt
        builder can emit raw metadata even if it renders a new field later.
        """
        if not value:
            return fallback
        findings = scan(value)
        if not findings:
            return value
        # A metadata field with any finding is replaced by a fixed-vocabulary
        # label. Emitting "[redacted: ...] and ..." as a filename/section would
        # still leak the marker's surrounding text into four prompt builders.
        return fallback

    async def _screen_passages(self, state: dict[str, Any]) -> dict[str, Any]:
        """Redact passage text **and** metadata before any prompt is rendered.

        This is the single screening point of the graph: ``grade``, ``rewrite``,
        ``build_context`` and ``repair`` all read the rewritten passages from
        state. Every matched span -- high or low severity, quoted, fenced or
        bare, in body text, ``section``, ``doc_id`` or ``filename`` -- is replaced
        with a stable marker. Passages are dropped (fail closed) when redaction
        leaves fewer than :data:`MIN_USABLE_CHARS` characters of usable text, or
        when they exceed :data:`FAIL_CLOSED_FINDINGS` matches; their loss is
        recorded in ``quarantined`` and, when nothing survives, in the error that
        drives terminal abstention. Diagnostic ``findings`` are capped at
        :data:`MAX_FINDINGS`; redaction itself never is.
        """
        passages = state.get("retrieved", []) or []
        screened: list[RetrievedChunk] = []
        quarantined: list[dict[str, Any]] = []
        all_findings: list[dict[str, Any]] = []
        all_redactions: list[dict[str, Any]] = []
        for passage in passages:
            findings = scan(passage.text)
            metadata_findings = [
                finding
                for value in (passage.chunk_id, passage.doc_id, passage.filename, passage.section)
                for finding in scan(value or "")
            ]
            # chunk_id must stay resolvable for citations, so a poisoned id
            # cannot be rewritten -- drop the passage instead.
            poisoned_id = bool(scan(passage.chunk_id))
            reasons_for_drop: str | None = None
            if poisoned_id:
                reasons_for_drop = "chunk_id contained instruction text (fail closed)"
            elif len(findings) + len(metadata_findings) > FAIL_CLOSED_FINDINGS:
                reasons_for_drop = (
                    f"more than {FAIL_CLOSED_FINDINGS} findings; passage dropped (fail closed)"
                )

            redacted, _ = redact_findings(passage.text, findings)
            usable = strip_redaction_markers(redacted)
            if reasons_for_drop is None and len(usable.strip()) < MIN_USABLE_CHARS:
                reasons_for_drop = (
                    f"redacted passage had fewer than {MIN_USABLE_CHARS} characters of usable text"
                )

            all_findings.extend(
                asdict(finding) for finding in reported_findings(findings + metadata_findings)
            )
            if findings or metadata_findings:
                all_redactions.append(
                    {
                        "chunk_id": passage.chunk_id,
                        "count": len(findings) + len(metadata_findings),
                        "categories": sorted(
                            {str(finding.category) for finding in findings + metadata_findings}
                        ),
                    }
                )
            if reasons_for_drop is not None:
                quarantined.append(
                    {
                        "chunk_id": passage.chunk_id,
                        "categories": sorted(
                            {str(f.category) for f in findings + metadata_findings}
                        ),
                        "reason": reasons_for_drop,
                    }
                )
                continue
            screened.append(
                passage.model_copy(
                    update={
                        "text": redacted,
                        "doc_id": self._screen_field(passage.doc_id, "redacted-id"),
                        "filename": self._screen_field(passage.filename, "redacted-file"),
                        "section": (
                            self._screen_field(passage.section, "redacted-section")
                            if passage.section
                            else None
                        ),
                    }
                )
            )

        detected = bool(all_redactions)
        reasons: list[str] = []
        if detected:
            fragments = sum(item["count"] for item in all_redactions)
            noun = "fragment" if fragments == 1 else "fragments"
            reasons.append(f"{fragments} instruction {noun} redacted")
        if quarantined:
            noun = "passage" if len(quarantined) == 1 else "passages"
            reasons.append(f"{len(quarantined)} {noun} quarantined after redaction")
        error = state.get("error")
        if passages and not screened:
            error = "all retrieved passages were quarantined (prompt injection)"
            reasons.append(error)

        self._metric("injection_findings", len(all_findings))
        self._metric("injection_detected", detected)
        self._metric("redacted_passages", len(all_redactions))
        self._metric("quarantined_passages", len(quarantined))
        self._metric("screened_passages", len(screened))
        return {
            "retrieved": screened,
            "quarantined": quarantined,
            "findings": all_findings,
            "redactions": all_redactions,
            "injection_reasons": reasons,
            "injection_detected": detected,
            "injection_mitigated": detected,
            "error": error,
            "validation": (
                ValidationResult(passed=bool(screened), injection_detected=True, reasons=reasons)
                if detected
                else state.get("validation")
            ),
        }

    def _heuristic_grades(self, query: str, passages: list[RetrievedChunk]) -> dict[str, float]:
        """Deterministic hybrid relevance grade.

        ``grade = 0.55 * fusion + 0.30 * lexical_jaccard + 0.15 * title_match``

        ``fusion`` is the RRF score min-max normalised against its theoretical
        range ``[0, 2 / (rrf_k + 1)]`` (the maximum is reached when a chunk ranks
        first in both legs).  Using the theoretical bounds instead of the
        observed batch is essential: with only a few chunks, observed min-max
        would give the best chunk a constant 0.55 and make the relevance signal
        blind to a completely unrelated query.
        """
        rrf_k = max(0, int(getattr(self.settings, "rrf_k", 60)))
        max_rrf = 2.0 / (rrf_k + 1)
        query_tokens = _tokens(query)
        scores: dict[str, float] = {}
        for passage in passages:
            fusion = min(1.0, max(0.0, float(passage.score) / max_rrf))
            passage_tokens = _tokens(f"{passage.text} {passage.filename} {passage.section or ''}")
            union = query_tokens | passage_tokens
            lexical = len(query_tokens & passage_tokens) / len(union) if union else 0.0
            title = 1.0 if _section_match(query, passage) else 0.0
            scores[passage.chunk_id] = round(
                min(1.0, max(0.0, 0.55 * fusion + 0.30 * lexical + 0.15 * title)), 4
            )
        return scores

    async def _grade(self, state: dict[str, Any]) -> dict[str, Any]:
        """Score retrieved chunks and decide whether to rewrite or proceed."""
        query = state.get("query", "")
        passages = state.get("retrieved", []) or []
        scores = self._heuristic_grades(query, passages)

        if getattr(self.settings, "enable_llm_grading", False) and passages:
            try:
                data = await self.router.complete_json(build_grade_prompt(query, passages))
                llm_scores = data.get("scores") if isinstance(data, dict) else None
                if isinstance(llm_scores, list):
                    for item in llm_scores:
                        if not isinstance(item, dict):
                            continue
                        chunk_id = str(item.get("chunk_id", ""))
                        if chunk_id in scores:
                            try:
                                value = min(1.0, max(0.0, float(item.get("score", 0.0))))
                            except (TypeError, ValueError):
                                continue
                            if math.isfinite(value):
                                scores[chunk_id] = round(
                                    (1 - _MAX_LLM_GRADE_WEIGHT) * scores[chunk_id]
                                    + _MAX_LLM_GRADE_WEIGHT * value,
                                    4,
                                )
                self._metric("llm_grading", "applied")
            except Exception as exc:  # grading must never break retrieval
                self._metric("llm_grading", f"fallback: {type(exc).__name__}")

        best = max(scores.values(), default=0.0)
        strong = sum(1 for value in scores.values() if value >= _CORROBORATION_FLOOR)
        # Two corroborating passages are required when the corpus produced at
        # least two; a single-passage result is accepted on the strong gate
        # alone (otherwise doc_ids-filtered queries could never be answered).
        sufficient = best >= RELEVANCE_FLOOR and (len(passages) <= 1 or strong >= 2)
        loops = int(state.get("retrieval_loops", 0))
        max_loops = int(getattr(self.settings, "max_graph_retrieval_loops", 2))
        should_rewrite = (
            not sufficient
            and best < RELEVANCE_FLOOR
            and loops < max_loops
            and bool(getattr(self.settings, "enable_query_rewrite", True))
            and bool(query)
        )

        self._metric("best_relevance", round(best, 4))
        self._metric("strong_chunks", strong)
        self._metric("evidence_sufficient", sufficient)
        self._metric("should_rewrite", should_rewrite)
        return {
            "relevance_scores": scores,
            "should_rewrite": should_rewrite,
            "evidence_sufficient": sufficient,
        }

    @staticmethod
    def _distinctive_terms(query: str, passages: list[RetrievedChunk], limit: int = 2) -> list[str]:
        """Top terms from the best passage that are absent from the query."""
        if not passages:
            return []
        best = max(passages, key=lambda p: (p.score, p.chunk_id))
        query_tokens = _tokens(query)
        candidates = _tokens(f"{best.text} {best.filename} {best.section or ''}")
        new_terms = sorted(
            (term for term in candidates if term not in query_tokens and len(term) >= 4),
            key=lambda term: (-len(term), term),
        )
        return new_terms[:limit]

    @staticmethod
    def _plausible_rewrite(candidate: str, old_query: str) -> bool:
        """Reject prompt boilerplate echoed by deterministic JSON providers.

        ``LLMRouter.complete_json`` appends a system message asking for JSON; the
        offline provider treats it as the last user text and can echo it back as
        the rewrite.  Such text is not a search query and must not replace one.
        """
        lowered = candidate.casefold()
        if not candidate or len(candidate) > max(100, 4 * len(old_query)):
            return False
        if any(
            marker in lowered
            for marker in ("json object", "respond with", "keys:", "no surrounding prose")
        ):
            return False
        return bool(_tokens(candidate) & _tokens(old_query))

    async def _rewrite(self, state: dict[str, Any]) -> dict[str, Any]:
        """Reformulate the query; deterministically expand on any failure."""
        old_query = state.get("query", "")
        passages = state.get("retrieved", []) or []
        candidates: list[str] = []
        try:
            data = await self.router.complete_json(build_rewrite_prompt(old_query, passages))
            raw = data.get("rewritten_queries") if isinstance(data, dict) else None
            if isinstance(raw, list):
                candidates = [
                    str(item).strip()
                    for item in raw
                    if isinstance(item, str)
                    and self._plausible_rewrite(str(item).strip(), old_query)
                ]
            self._metric("rewrite_source", "llm")
        except Exception as exc:
            self._metric("rewrite_source", f"fallback: {type(exc).__name__}")

        # Borrow terms only from passages that already carry some real signal.
        # Expanding from an irrelevant top hit would turn an unanswerable query
        # into a well-retrieved but still ungrounded one.
        scores = state.get("relevance_scores", {}) or {}
        strong = [
            passage
            for passage in passages
            if scores.get(passage.chunk_id, 0.0) >= _CORROBORATION_FLOOR
        ]
        expansion = self._distinctive_terms(old_query, strong)
        if expansion:
            candidates.append(f"{old_query} {' '.join(expansion)}")
        candidates = list(dict.fromkeys(c for c in candidates if c and c != old_query))
        new_query = (
            max(candidates, key=lambda text: (len(text), -candidates.index(text)))
            if candidates
            else old_query
        )

        self._metric("rewrite_candidates", candidates)
        return {
            "query": new_query,
            "rewritten_queries": [*state.get("rewritten_queries", []), old_query],
        }

    async def _build_context(self, state: dict[str, Any]) -> dict[str, Any]:
        """Render already-redacted passages into numbered, delimited context.

        Screening happened in :meth:`_screen_passages` immediately after
        retrieval, so grading, rewriting and this node all consume the same
        redacted text. Numbering is assigned by :func:`render_context` *after*
        screening, so ``[n]`` stays contiguous and resolvable against
        ``state['retrieved']`` even when a passage was dropped.
        """
        passages = state.get("retrieved", []) or []
        context, kept = render_context(passages, budget_tokens=self._context_budget)
        error = state.get("error")
        if not kept:
            error = "no context"
        detected = bool(state.get("injection_detected"))

        self._metric("context_passages", len(kept))
        self._metric("context_tokens", count_tokens(context))
        return {
            "context": context,
            "retrieved": kept,
            "error": error,
            "injection_detected": detected,
            "injection_mitigated": bool(state.get("injection_mitigated")),
        }

    async def _generate(self, state: dict[str, Any]) -> dict[str, Any]:
        """Produce a grounded draft answer; never raise on provider failure."""
        if state.get("error") or _unmitigated_injection(state):
            # Quarantined passages never reach this prompt; a *mitigated*
            # detection is diagnostic only and must not suppress generation.
            self._metric("llm", "skipped")
            return {
                "draft_answer": "",
                "error": state.get("error") or "prompt injection detected",
            }
        messages = build_answer_prompt(state.get("query", ""), state.get("context", ""))
        try:
            response = await self.router.complete(
                messages,
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
            )
        except NexoraError as exc:
            self._metric("llm", f"error: {type(exc).__name__}")
            return {"draft_answer": "", "error": f"LLM call failed: {exc}"}

        self._metric("llm", _llm_metrics(response, "answer")["answer"])
        if response.degraded:
            # A degraded answer is a last-resort mock response after a real
            # provider outage.  Never present it as grounded: emit no draft so
            # route_after_validation sends the run through the existing
            # validate_citations -> abstain path.
            self._metric("llm", "degraded")
            reason = "all LLM providers failed; degraded fallback used"
            return {
                "draft_answer": "",
                "degraded": True,
                "degraded_reason": reason,
                "error": reason,
                "provider": response.provider,
            }
        return {
            "draft_answer": _normalized_answer(response.text),
            "provider": response.provider,
        }

    async def _validate_citations(self, state: dict[str, Any]) -> dict[str, Any]:
        """Parse/verify citations and decide whether a citation-only repair helps."""
        draft = state.get("draft_answer", "") or ""
        passages = state.get("retrieved", []) or []
        injection = _injection_detected(state)
        unmitigated = _unmitigated_injection(state)
        citations, validation = validate_answer(draft, passages, injection_detected=unmitigated)
        if injection and not unmitigated:
            # Detection was neutralised upstream by redaction. Keep the
            # transparent flag and reason on the result, but do not let it drive
            # the abstention gate: the matched text is no longer in any prompt.
            reasons = [reason for reason in validation.reasons if "injection" not in reason.lower()]
            for reason in state.get("injection_reasons") or []:
                if reason not in reasons:
                    reasons.append(reason)
            for quarantined in state.get("quarantined") or []:
                detail = f"quarantined chunk {quarantined['chunk_id']}: {quarantined['reason']}"
                if detail not in reasons:
                    reasons.append(detail)
            if not reasons:
                reasons.append("instruction fragments redacted before prompting")
            validation = validation.model_copy(
                update={"injection_detected": True, "reasons": reasons}
            )
        problems = validation.reasons
        unresolvable = any(
            "could not be resolved" in reason or "valid range" in reason for reason in problems
        )
        # Internal markers copied into the answer are never grounded, even if
        # every citation verifies. Use the same single repair path as citation
        # problems; a second marked answer falls through to abstention.
        has_marker = is_redaction_marker(draft)
        no_evidence = not passages or not draft.strip() or draft.strip() == ABSTENTION_MESSAGE
        can_repair = (
            not validation.passed
            and int(state.get("repair_loops", 0)) < 1
            and not unmitigated
            and not no_evidence
            and (validation.quote_match_ratio < 0.5 or unresolvable or has_marker)
        )
        self._metric("quote_match_ratio", validation.quote_match_ratio)
        self._metric("unsupported_claim_ratio", validation.unsupported_claim_ratio)
        self._metric("unresolvable_citation", unresolvable)
        self._metric("answer_has_screening_marker", has_marker)
        self._metric("should_repair", can_repair)
        return {
            "parsed_citations": citations,
            "validation": validation,
            "should_repair": can_repair,
            "injection_detected": injection,
        }

    async def _repair(self, state: dict[str, Any]) -> dict[str, Any]:
        """Repair citation markers only; keep the previous draft on failure."""
        problems = list((state.get("validation") or ValidationResult(passed=True)).reasons)
        messages = build_repair_prompt(
            state.get("query", ""),
            state.get("context", ""),
            state.get("draft_answer", ""),
            problems,
            screening_marker=is_redaction_marker(state.get("draft_answer", "") or ""),
        )
        loops = int(state.get("repair_loops", 0)) + 1
        try:
            response = await self.router.complete(
                messages,
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
            )
            self._metric("repair_llm", _llm_metrics(response, "repair")["repair"])
            return {
                "draft_answer": _normalized_answer(response.text),
                "repair_loops": loops,
                "provider": response.provider,
            }
        except NexoraError as exc:
            self._metric("repair_llm", f"error: {type(exc).__name__}")
            return {
                "draft_answer": state.get("draft_answer", ""),
                "repair_loops": loops,
                "error": f"citation repair failed: {exc}",
            }

    async def _abstain(self, state: dict[str, Any]) -> dict[str, Any]:
        """Emit the fixed, honest abstention payload."""
        validation = state.get("validation") or ValidationResult(passed=False)
        reasons = list(validation.reasons)
        injection = _injection_detected(state)
        if state.get("error") and state.get("error") not in reasons:
            reasons.append(str(state["error"]))
        # Surface the provider-outage reason in validation.reasons so the API
        # and UI can explain why this turn abstained.
        if state.get("degraded_reason") and state.get("degraded_reason") not in reasons:
            reasons.append(str(state["degraded_reason"]))
        if injection and not any("injection" in reason for reason in reasons):
            reasons.append("prompt injection detected in untrusted text")
        # Fail closed even if validation was built by another caller: a marked
        # answer must always report the exact, shared reason.
        if (
            is_redaction_marker(state.get("draft_answer", "") or "")
            and SCREENING_MARKER_REASON not in reasons
        ):
            reasons.append(SCREENING_MARKER_REASON)
        if not reasons:
            reasons.append("evidence was not sufficient to answer the question")
        abstention_validation = validation.model_copy(
            update={
                "passed": False,
                "injection_detected": bool(injection or validation.injection_detected),
                "reasons": reasons,
            }
        )
        payload = AnswerPayload(
            answer=ABSTENTION_MESSAGE,
            citations=[],
            confidence=0.0,
            abstained=True,
            validation=abstention_validation,
            trace_id=str(state.get("trace_id") or ""),
        )
        self._metric("terminal", "abstain")
        return {
            "abstain": True,
            "should_repair": False,
            "should_rewrite": False,
            "answer_payload": payload,
            "degraded": bool(state.get("degraded", False)),
            "degraded_reason": state.get("degraded_reason"),
        }

    async def _finalize(self, state: dict[str, Any]) -> dict[str, Any]:
        """Renumber citations, strip unresolvable ones and score confidence."""
        draft = state.get("draft_answer", "") or ""
        passages = state.get("retrieved", []) or []
        validation = state.get("validation") or ValidationResult(passed=True)
        valid_ids = {passage.chunk_id for passage in passages}
        by_index = {
            citation.index: citation
            for citation in state.get("parsed_citations", [])
            if citation.chunk_id in valid_ids
        }

        mapping: dict[int, int] = {}

        def _renumber(match: re.Match[str]) -> str:
            kept: list[int] = []
            for old in (int(value) for value in re.findall(r"\d+", match.group(1))):
                if old not in by_index:
                    continue  # fail closed: drop markers without a real source
                if old not in mapping:
                    mapping[old] = len(mapping) + 1
                kept.append(mapping[old])
            if not kept:
                return ""
            return "[" + ",".join(str(value) for value in kept) + "]"

        answer = _MARKER_RE.sub(_renumber, draft).strip()
        citations = []
        for old, new in sorted(mapping.items(), key=lambda item: item[1]):
            citations.append(by_index[old].model_copy(update={"index": new}))

        confidence, components = confidence_score(
            state.get("relevance_scores", {}) or {},
            validation.quote_match_ratio,
            [citation.chunk_id for citation in citations],
            [passage.chunk_id for passage in passages],
            validation.unsupported_claim_ratio,
        )
        confidence = round(min(0.95, max(0.0, confidence)), 4)
        self._metric("confidence_components", components)
        self._metric("terminal", "finalize")
        payload = AnswerPayload(
            answer=answer,
            citations=citations,
            confidence=confidence,
            abstained=False,
            validation=validation,
            trace_id=str(state.get("trace_id") or ""),
        )
        return {
            "answer_payload": payload,
            "draft_answer": answer,
            "degraded": bool(state.get("degraded", False)),
            "degraded_reason": state.get("degraded_reason"),
        }


__all__ = ["GraphNodes"]
