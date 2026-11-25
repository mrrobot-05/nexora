"""Compile and expose the LangGraph agentic RAG workflow.

Public entry points::

    graph = build_graph(settings, repo)      # cached per process
    response = asyncio.run(graph.answer(request))
    response = answer_sync(request)          # scripts / tests

The compiled graph owns two bounded cycles: ``retrieve -> grade -> rewrite ->
retrieve`` and ``validate_citations -> repair -> validate_citations``.  Both are
guarded in the nodes (loop counters) and by the ``recursion_limit`` on invoke.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from typing import Any

from langgraph.graph import END, START, StateGraph

from nexora.config import Settings, get_settings
from nexora.core.errors import ValidationError
from nexora.core.ids import new_trace_id
from nexora.llm.registry import LLMRouter, ProviderRegistry
from nexora.models import AnswerPayload, GraphState, QueryRequest, QueryResponse, ValidationResult
from nexora.observability.tracing import (
    TraceRecorder,
    TraceStore,
    reset_active_recorder,
    set_active_recorder,
)
from nexora.storage.db import init_db
from nexora.storage.repository import Repository

from .nodes import GraphNodes, _evidence_sufficient, _unmitigated_injection
from .state import initial_state

RECURSION_LIMIT = 40

#: Names of the nodes, in their canonical execution order (used for topology tests).
NODE_NAMES = (
    "parse_query",
    "retrieve",
    "screen_passages",
    "grade",
    "rewrite",
    "build_context",
    "generate",
    "validate_citations",
    "repair",
    "abstain",
    "finalize",
)


def route_after_parse(state: GraphState) -> str:
    """Block an injected query before retrieval or any grading prompt is built."""
    if state.get("query_blocked") or state.get("error"):
        return "abstain"
    return "retrieve"


def route_after_grade(state: GraphState) -> str:
    """Route the retrieval/rewrite cycle and the no-evidence exit."""
    if state.get("error"):
        return "abstain"
    if state.get("should_rewrite"):
        return "rewrite"
    if _evidence_sufficient(state):
        return "build_context"
    return "abstain"


def _trace_model(metrics: Any) -> str | None:
    """Best-effort model name from the LLM span details in ``state['metrics']``."""
    if not isinstance(metrics, dict):
        return None
    for node in ("generate", "validate_citations", "repair", "parse_query"):
        detail = metrics.get(node)
        if isinstance(detail, dict) and detail.get("model"):
            return str(detail["model"])
    return None


def _compact_trace_chunk(chunk: Any) -> dict[str, Any]:
    """Drop chunk text; keep the provenance and scores useful in a trace view."""

    def field(name: str) -> Any:
        if isinstance(chunk, dict):
            return chunk.get(name)
        return getattr(chunk, name, None)

    return {
        "chunk_id": field("chunk_id"),
        "doc_id": field("doc_id"),
        "filename": field("filename"),
        "page": field("page"),
        "section": field("section"),
        "score": field("score"),
        "dense_score": field("dense_score"),
        "sparse_score": field("sparse_score"),
    }


def _retrieval_trace(final_state: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Additive retrieval diagnostics for evaluation and the UI trace view.

    Deliberately lives under its own top-level ``retrieval`` key: the API and UI
    consume ``graph_trace['spans']``/``graph_trace['metrics']`` as a node→span
    mapping and must keep seeing exactly the shapes they expect.
    """
    retrieved = list(final_state.get("retrieved") or [])
    dense = list(final_state.get("dense_candidates") or [])
    sparse = list(final_state.get("sparse_candidates") or [])
    scores = final_state.get("relevance_scores") or {}
    return {
        "retrieved_chunk_ids": [_compact_trace_chunk(c)["chunk_id"] for c in retrieved],
        "retrieved": [_compact_trace_chunk(c) for c in retrieved[:10]],
        "dense_chunk_ids": [_compact_trace_chunk(c)["chunk_id"] for c in dense],
        "sparse_chunk_ids": [_compact_trace_chunk(c)["chunk_id"] for c in sparse],
        "relevance_scores": dict(scores) if isinstance(scores, dict) else {},
        "rewritten_queries": list(final_state.get("rewritten_queries") or []),
        "evidence_sufficient": _evidence_sufficient(final_state),
        "provider": final_state.get("provider"),
        "model": _trace_model(metrics),
    }


def route_after_validation(state: GraphState) -> str:
    """Route citation repair, terminal abstention or finalization."""
    if _unmitigated_injection(state):
        return "abstain"
    if state.get("error") and not (state.get("draft_answer") or "").strip():
        return "abstain"
    if state.get("should_repair"):
        return "repair"
    validation = state.get("validation")
    if validation is None or validation.passed:
        return "finalize"
    return "abstain"


def build_workflow(nodes: GraphNodes, settings: Settings) -> Any:
    """Compile the :class:`~langgraph.graph.StateGraph` for *nodes*."""
    workflow: StateGraph[GraphState] = StateGraph(GraphState)
    for name in NODE_NAMES:
        workflow.add_node(name, getattr(nodes, name))

    workflow.add_edge(START, "parse_query")
    workflow.add_conditional_edges(
        "parse_query",
        route_after_parse,
        {"retrieve": "retrieve", "abstain": "abstain"},
    )
    workflow.add_edge("retrieve", "screen_passages")
    workflow.add_edge("screen_passages", "grade")
    workflow.add_conditional_edges(
        "grade",
        route_after_grade,
        {"rewrite": "rewrite", "build_context": "build_context", "abstain": "abstain"},
    )
    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("build_context", "generate")
    workflow.add_edge("generate", "validate_citations")
    workflow.add_conditional_edges(
        "validate_citations",
        route_after_validation,
        {"repair": "repair", "abstain": "abstain", "finalize": "finalize"},
    )
    workflow.add_edge("repair", "validate_citations")
    workflow.add_edge("abstain", END)
    workflow.add_edge("finalize", END)
    return workflow.compile()


class NexoraGraph:
    """Facade around the compiled graph: one trace, one response, no raised provider errors."""

    def __init__(
        self,
        nodes: GraphNodes,
        settings: Settings,
        trace_store: TraceStore | None = None,
        repo: Repository | None = None,
    ) -> None:
        self.nodes = nodes
        self.settings = settings
        self.repo = repo if repo is not None else getattr(nodes, "repo", None)
        self.trace_store = trace_store or TraceStore(settings)
        self.graph = build_workflow(nodes, settings)
        self.recursion_limit = RECURSION_LIMIT
        self._owned_db: Any = None

    @staticmethod
    def _validate_request(request: QueryRequest) -> None:
        if not isinstance(request, QueryRequest):
            raise ValidationError("request must be a QueryRequest")
        query = request.query
        if not isinstance(query, str) or not 1 <= len(query.strip()) <= 4000:
            raise ValidationError(
                "query length must be between 1 and 4000 characters",
                details={"query": query[:80] if isinstance(query, str) else None},
            )

    @staticmethod
    def _abstention(trace_id: str, reason: str) -> AnswerPayload:
        return AnswerPayload(
            answer="I don't have enough reliable evidence in the provided documents to answer that.",
            citations=[],
            confidence=0.0,
            abstained=True,
            validation=ValidationResult(
                passed=False,
                reasons=[reason],
            ),
            trace_id=trace_id,
        )

    async def answer(self, request: QueryRequest) -> QueryResponse:
        """Run one query through the graph and persist its trace.

        Client mistakes (an empty or over-long query) raise ``ValidationError``.
        Provider, retrieval and node failures are converted into an abstained
        response so the API layer never has to catch infrastructure exceptions.
        """
        self._validate_request(request)
        trace_id = new_trace_id()
        recorder = TraceRecorder(trace_id)
        token = set_active_recorder(recorder)
        started = time.perf_counter()
        final_state: dict[str, Any] = {}
        try:
            initial = initial_state(request, trace_id)
            final_state = await self.graph.ainvoke(
                initial,
                config={
                    "recursion_limit": self.recursion_limit,
                    "configurable": {"trace_id": trace_id},
                },
            )
            payload = final_state.get("answer_payload")
            if not isinstance(payload, AnswerPayload):
                payload = self._abstention(trace_id, "the workflow did not emit an answer payload")
        except ValidationError:
            raise
        except Exception as exc:
            payload = self._abstention(trace_id, f"{type(exc).__name__}: {exc}")
        finally:
            reset_active_recorder(token)

        latency_ms = round(max(0.0, (time.perf_counter() - started) * 1000.0), 4)
        # The trace id on the payload always matches the one on the response.
        payload = payload.model_copy(update={"trace_id": trace_id})
        response = QueryResponse(
            answer=payload.answer,
            citations=list(payload.citations),
            confidence=round(min(0.95, max(0.0, payload.confidence)), 4),
            abstained=bool(payload.abstained),
            validation=payload.validation,
            trace_id=trace_id,
            latency_ms=latency_ms,
            degraded=bool(final_state.get("degraded", False)),
        )

        metrics = dict(final_state.get("metrics") or {})
        trace_data = recorder.to_dict()
        trace_data["metrics"] = metrics
        trace_data["query"] = request.query
        trace_data["provider"] = final_state.get("provider")
        trace_data["abstained"] = response.abstained
        retrieval = _retrieval_trace(final_state, metrics)
        trace_data["retrieval"] = retrieval
        # TraceStore also accepts a mapping, so the JSON trace file carries the
        # ranking too (the runner can read either the file or the SQLite trace).
        self.trace_store.save(trace_data)
        if self.repo is not None:
            # Persistence must never fail a query.
            with suppress(Exception):
                self.repo.save_trace(
                    response.model_dump(mode="json"),
                    graph_trace={
                        **trace_data,
                        "metrics": metrics,
                        "rewritten_queries": final_state.get("rewritten_queries", []),
                        "retrieved_count": len(final_state.get("retrieved") or []),
                        "provider": final_state.get("provider"),
                        "retrieval": retrieval,
                    },
                    provider=final_state.get("provider"),
                )
        return response

    async def aclose(self) -> None:
        """Release an owned database handle (no-op for injected repositories)."""
        if self._owned_db is not None:
            self._owned_db.close()
            self._owned_db = None


_GRAPH_CACHE: dict[tuple[Any, ...], NexoraGraph] = {}


def _cache_key(settings: Settings, repo: Repository | None) -> tuple[Any, ...]:
    return (settings.model_dump_json(), id(repo) if repo is not None else None)


def build_graph(settings: Settings | None = None, repo: Repository | None = None) -> NexoraGraph:
    """Build (and cache per process) the full graph stack.

    ``build_index_stack`` wires the embedder, Chroma, BM25, indexer and retriever;
    ``ProviderRegistry``/``LLMRouter`` wire the LLM fallback chain.  When no
    repository is supplied one is created from ``settings.db_path`` and owned by
    the returned graph.
    """
    settings = settings or get_settings()
    key = _cache_key(settings, repo)
    cached = _GRAPH_CACHE.get(key)
    if cached is not None:
        return cached

    owned_db: Any = None
    if repo is None:
        owned_db = init_db(settings.db_path)
        repo = Repository(owned_db)

    from nexora.indexing.service import build_index_stack

    _, retriever = build_index_stack(settings, repo)
    router = LLMRouter(ProviderRegistry(settings))
    trace_store = TraceStore(settings)
    nodes = GraphNodes(retriever, router, repo, settings, trace_store)
    graph = NexoraGraph(nodes, settings, trace_store=trace_store, repo=repo)
    graph._owned_db = owned_db
    _GRAPH_CACHE[key] = graph
    return graph


def reset_graph_cache() -> list[NexoraGraph]:
    """Drop the process cache and close owned databases; return evicted graphs."""
    evicted = list(_GRAPH_CACHE.values())
    _GRAPH_CACHE.clear()
    for graph in evicted:
        if graph._owned_db is not None:
            with suppress(Exception):  # pragma: no cover - defensive cleanup
                graph._owned_db.close()
            graph._owned_db = None
    return evicted


def answer_sync(request: QueryRequest, settings: Settings | None = None) -> QueryResponse:
    """Synchronous convenience wrapper for scripts and tests."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError("answer_sync cannot be called from a running event loop")
    return asyncio.run(build_graph(settings).answer(request))


__all__ = [
    "NODE_NAMES",
    "RECURSION_LIMIT",
    "NexoraGraph",
    "answer_sync",
    "build_graph",
    "build_workflow",
    "reset_graph_cache",
    "route_after_grade",
    "route_after_parse",
    "route_after_validation",
]
