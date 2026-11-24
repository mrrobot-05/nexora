"""LangGraph state contract for the agentic RAG workflow.

``GraphState`` is defined once in :mod:`nexora.models` (the authoritative
``docs/ARCHITECTURE.md`` §3 contract) and re-exported here so graph code has a
single, import-light entry point.  :func:`initial_state` builds the first partial
state for a request and binds the trace id to the logging context variable.

Deliberately lightweight: this module imports only the domain models and the two
tiny core helpers.  LangGraph, retrieval and LLM packages are imported by
:mod:`nexora.graph.workflow` instead.
"""

from __future__ import annotations

import unicodedata

from nexora.core.ids import new_trace_id
from nexora.core.logging import set_request_id
from nexora.models import (
    AnswerPayload,
    Citation,
    DocumentMeta,
    GraphState,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    ValidationResult,
)

__all__ = [
    "AnswerPayload",
    "Citation",
    "DocumentMeta",
    "GraphState",
    "QueryRequest",
    "QueryResponse",
    "RetrievedChunk",
    "ValidationResult",
    "initial_state",
]


def initial_state(request: QueryRequest, trace_id: str | None = None) -> GraphState:
    """Return the initial partial state for *request*.

    The query is NFKC-normalized and whitespace-collapsed here (the node repeats
    the check so it also works when a state is built by hand); no other work is
    performed.  ``trace_id`` is generated when omitted and immediately bound to
    the logging request-id context variable.
    """
    tid = str(trace_id) if trace_id else new_trace_id()
    set_request_id(tid)
    query = " ".join(unicodedata.normalize("NFKC", request.query).split())
    return {
        "request": request,
        "query": query,
        "doc_ids": list(request.doc_ids) if request.doc_ids is not None else None,
        "trace_id": tid,
        "rewritten_queries": [],
        "retrieval_loops": 0,
        "repair_loops": 0,
        "metrics": {},
    }
