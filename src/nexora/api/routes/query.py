"""Routes for asking questions and inspecting query traces."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Query, Request

from nexora.api.deps import get_graph, get_repo, get_trace_store
from nexora.api.schemas import (
    Citation,
    QueryRequest,
    QueryResponse,
    TraceDetail,
    TraceListResponse,
    TraceSummary,
)
from nexora.core.errors import ProviderUnavailableError, RateLimitedError, ValidationError
from nexora.core.ids import new_trace_id
from nexora.core.logging import get_logger
from nexora.models import ValidationResult
from nexora.validation.citations import ABSTENTION_MESSAGE

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["query"])


@router.post("/query", response_model=QueryResponse, summary="Ask a grounded question")
async def query(request: Request, body: QueryRequest) -> QueryResponse:
    """Run one query through the graph and measure end-to-end latency.

    IP rate limiting is enforced by ``RateLimitMiddleware`` for this path, so
    it is not consumed a second time here. A provider outage is a degraded
    abstention, never a 500.
    """
    if not body.query or not body.query.strip():
        raise ValidationError("query must not be empty", details={"field": "query"})

    graph = get_graph(request)
    started = time.perf_counter()
    try:
        response = await graph.answer(body)
    except (ProviderUnavailableError, RateLimitedError) as exc:
        # Defensive: the graph normally converts provider failures itself, but
        # an injected router can raise directly. Keep the HTTP contract stable.
        logger.warning("provider outage converted to abstention: %s", exc)
        response = QueryResponse(
            answer=ABSTENTION_MESSAGE,
            citations=[],
            confidence=0.0,
            abstained=True,
            validation=ValidationResult(passed=False, reasons=[str(exc)]),
            trace_id=new_trace_id(),
            latency_ms=0.0,
            degraded=True,
        )
    response.latency_ms = round(max(0.0, (time.perf_counter() - started) * 1000.0), 4)
    return response


@router.get("/traces", response_model=TraceListResponse, summary="List recent query traces")
def list_traces(
    request: Request,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> TraceListResponse:
    rows = get_repo(request).list_traces(limit=limit, offset=offset)
    items = [
        TraceSummary(
            trace_id=str(row.get("trace_id") or ""),
            query=str(row.get("query") or (row.get("graph_trace") or {}).get("query") or ""),
            abstained=bool(row.get("abstained", False)),
            confidence=float(row.get("confidence") or 0.0),
            latency_ms=float(row.get("latency_ms") or 0.0),
            provider=row.get("provider"),
            model=row.get("model"),
            created_at=str(row.get("created_at") or ""),
        )
        for row in rows
    ]
    return TraceListResponse(items=items)


def _duration(value: Any) -> float:
    """Trace metrics may hold nested diagnostics; only scalar timings are numbers."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _node_graph(row: dict, trace_data: dict) -> dict:
    """Shape node timings as ``{node: {duration_ms, status}}`` for the UI chart."""
    result: dict[str, dict] = {}
    for span in trace_data.get("spans") or []:
        if isinstance(span, dict) and span.get("name"):
            result[str(span["name"])] = {
                "duration_ms": _duration(span.get("duration_ms")),
                "status": str(span.get("status") or "ok"),
            }
    for node, duration in ((row.get("graph_trace") or {}).get("metrics") or {}).items():
        result.setdefault(str(node), {"duration_ms": _duration(duration), "status": "ok"})
    return result


@router.get("/traces/{trace_id}", response_model=TraceDetail, summary="Get one trace")
def get_trace(trace_id: str, request: Request) -> TraceDetail:
    row = get_repo(request).get_trace(trace_id)
    trace_data = get_trace_store(request).get(trace_id) or {}
    graph_trace = row.get("graph_trace") or {}
    metrics = dict(graph_trace.get("metrics") or trace_data.get("metrics") or {})
    citations = [
        Citation.model_validate(item)
        for item in (row.get("citations") or trace_data.get("citations") or [])
    ]
    return TraceDetail(
        trace_id=str(row.get("trace_id") or trace_id),
        query=str(row.get("query") or graph_trace.get("query") or trace_data.get("query") or ""),
        answer=str(row.get("answer") or ""),
        citations=citations,
        validation=dict(row.get("validation") or trace_data.get("validation") or {}),
        graph=_node_graph(row, trace_data),
        metrics=metrics,
        created_at=str(row.get("created_at") or ""),
    )
