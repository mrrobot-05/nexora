"""Canonical domain models for Nexora.

This module is the single source of truth for the data contracts frozen in
``docs/ARCHITECTURE.md`` §3 (Chunk, DocumentMeta, RetrievedChunk, Citation,
ValidationResult, AnswerPayload, QueryRequest, QueryResponse, GraphState).
``nexora.api.schemas`` re-exports these names so API consumers keep their
existing import path; ingestion-side models (:class:`PageContent`,
:class:`LoadedDocument`) are defined here as well and are documented in §3.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

DocumentStatus = Literal["pending", "processing", "ready", "failed"]


class _NexoraModel(BaseModel):
    """Shared base: mutable models which silently ignore unknown input fields."""

    model_config = ConfigDict(frozen=False, extra="ignore")


class Chunk(_NexoraModel):
    """A contiguous, embedded unit of a document, carrying full provenance."""

    chunk_id: str  # stable: new_chunk_id(doc_id, chunk_index)
    doc_id: str  # owning document
    text: str  # untrusted document text
    page: int | None = None  # 1-based page number; None for flat formats
    section: str | None = None  # heading/section path if detectable
    chunk_index: int  # 0-based order within the document
    token_count: int  # token count under the configured tokenizer
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentMeta(_NexoraModel):
    """Metadata row for an uploaded document."""

    doc_id: str
    filename: str  # sanitized, never a raw path
    sha256: str  # used for dedupe
    mime: str
    size_bytes: int
    pages: int
    chunks: int  # stored in SQLite as ``chunk_count``
    status: DocumentStatus = "pending"
    created_at: datetime
    tags: list[str] = Field(default_factory=list)


class RetrievedChunk(_NexoraModel):
    """A chunk returned by hybrid retrieval, with its fusion scores."""

    chunk_id: str
    doc_id: str
    text: str
    score: float  # fused RRF score used for final ordering
    dense_score: float | None = None  # raw Chroma similarity (higher = better)
    sparse_score: float | None = None  # raw BM25 score
    page: int | None = None
    section: str | None = None
    filename: str


class Citation(_NexoraModel):
    """A numbered source reference embedded in an answer."""

    index: int  # 1-based marker as rendered in the answer, e.g. [1]
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None = None
    quote: str  # verbatim excerpt that supports the claim


class ValidationResult(_NexoraModel):
    """Outcome of post-generation validation."""

    passed: bool
    citation_parse_ok: bool = True
    quote_match_ratio: float = 0.0  # fraction of quotes verified
    unsupported_claim_ratio: float = 0.0  # fraction of claims lacking evidence
    injection_detected: bool = False
    reasons: list[str] = Field(default_factory=list)
    #: Additive diagnostics for claim-support verification. ``support_method_counts``
    #: counts sentences resolved by exact/fuzzy quote, sentence-level
    #: containment, or not at all; ``sentence_support`` records the method per
    #: sentence in answer order. Both are empty for callers that skip validation.
    support_method_counts: dict[str, int] = Field(default_factory=dict)
    sentence_support: list[dict[str, str]] = Field(default_factory=list)


class AnswerPayload(_NexoraModel):
    """Full grounded answer returned by the graph and the API."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.0  # 0..1 heuristic from retrieval + validation
    abstained: bool = False
    validation: ValidationResult = Field(default_factory=lambda: ValidationResult(passed=True))
    trace_id: str


class QueryRequest(_NexoraModel):
    """Public request shape for POST /api/v1/query."""

    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = None  # overrides settings.final_top_k when provided
    doc_ids: list[str] | None = None  # optional retrieval filter
    stream: bool = False  # v1 returns the complete payload only


class QueryResponse(_NexoraModel):
    """Public response shape for POST /api/v1/query."""

    answer: str
    citations: list[Citation]
    confidence: float
    abstained: bool
    validation: ValidationResult
    trace_id: str
    latency_ms: float = 0.0
    #: True when every real provider failed and the answer is a degraded
    #: fallback.  Such responses are abstentions with confidence 0.0.
    degraded: bool = False


class PageContent(_NexoraModel):
    """One logical page (or one flat-format section) extracted from a file.

    ``page`` is 1-based for paged formats and ``None`` for flat formats such as
    TXT/MD/HTML/DOCX.  ``section`` is the heading active for this page/section.
    """

    page: int | None
    text: str
    section: str | None = None


class LoadedDocument(_NexoraModel):
    """Normalized extraction result handed from a loader to the chunker."""

    filename: str
    mime: str
    pages: list[PageContent]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        """All extracted page texts joined with blank lines."""
        return "\n\n".join(page.text for page in self.pages)


class GraphState(TypedDict, total=False):
    """Mutable state threaded through every LangGraph node.

    Keys (all optional because nodes read/write partial state):
      request          QueryRequest — original validated request.
      query            str — current query text; redacted at parse time and
                       rewritten on retry. The raw request is kept separately.
      query_blocked    bool — high/medium injection in the user query; routes
                       straight to abstain before retrieval or grading.
      rewritten_queries list[str] — history of rewrites for debugging.
      doc_ids          list[str] | None — optional document filter.
      trace_id         str — propagated into logging request_id contextvar.
      retrieved        list[RetrievedChunk] — current candidate evidence.
      dense_candidates list[RetrievedChunk] — raw dense results (diagnostics).
      sparse_candidates list[RetrievedChunk] — raw sparse results (diagnostics).
      relevance_scores dict[str, float] — chunk_id -> grade 0..1.
      retrieval_loops  int — number of retrieve/rewrite cycles so far.
      repair_loops     int — number of citation repair cycles so far.
      context          str — rendered, delimited untrusted context for the LLM.
      draft_answer     str — raw LLM output before validation.
      parsed_citations list[Citation] — citations parsed from draft_answer.
      validation       ValidationResult — latest validation outcome.
      answer_payload   AnswerPayload — final payload emitted on completion.
      provider         str — LLM provider actually used.
      should_rewrite   bool — conditional-edge flag from the grade node.
      should_repair    bool — conditional-edge flag from validation node.
      abstain          bool — terminal flag set by validation/abstain node.
      error            str | None — last recoverable error message.
      degraded         bool — True when a real provider failed and the graph
                       fell back to a degraded mock answer; forces abstention.
      degraded_reason  str | None — human-readable reason for the degradation,
                       carried into ``validation.reasons`` by the abstain node.
      metrics          dict[str, Any] — per-node latency/timing telemetry.
       quarantined      list[dict] — passages dropped by screening because
                        redaction left too little usable text.
       injection_mitigated bool — injection detected and neutralised by
                        redaction; surviving evidence is usable.
       findings         list[dict] — all injection findings from screening.
       redactions       list[dict] — per-passage redaction records.
       injection_reasons list[str] — human-readable redaction/quarantine notes.
    """

    request: QueryRequest
    query: str
    query_blocked: bool
    rewritten_queries: list[str]
    doc_ids: list[str] | None
    trace_id: str
    retrieved: list[RetrievedChunk]
    dense_candidates: list[RetrievedChunk]
    sparse_candidates: list[RetrievedChunk]
    relevance_scores: dict[str, float]
    retrieval_loops: int
    repair_loops: int
    context: str
    #: Passages dropped by screen_passages because redaction left too little
    #: usable text: chunk_id / categories / reason per entry.
    quarantined: list[dict[str, Any]]
    #: Injection was detected and redacted before any prompt was rendered;
    #: surviving evidence is usable, so no abstention is implied.
    injection_mitigated: bool
    #: Diagnostics from screening: every finding and every applied redaction.
    findings: list[dict[str, Any]]
    redactions: list[dict[str, Any]]
    injection_reasons: list[str]
    draft_answer: str
    parsed_citations: list[Citation]
    validation: ValidationResult
    answer_payload: AnswerPayload
    provider: str
    should_rewrite: bool
    should_repair: bool
    abstain: bool
    error: str | None
    degraded: bool
    degraded_reason: str | None
    metrics: dict[str, Any]


__all__ = [
    "AnswerPayload",
    "Chunk",
    "Citation",
    "DocumentMeta",
    "DocumentStatus",
    "GraphState",
    "LoadedDocument",
    "PageContent",
    "QueryRequest",
    "QueryResponse",
    "RetrievedChunk",
    "ValidationResult",
]
