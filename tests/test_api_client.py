"""HTTP-contract tests for the Streamlit-free Nexora client."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from frontend.api_client import (
    ApiError,
    Citation,
    Document,
    EvalRun,
    NexoraClient,
    QueryResult,
    SystemInfo,
    TraceSummary,
)

BASE = "http://api.test"
V1 = f"{BASE}/api/v1"


@pytest.fixture
def client() -> Iterator[NexoraClient]:
    with NexoraClient(BASE, sleep=lambda _: None) as instance:
        yield instance


def _document_payload(doc_id: str = "doc-1") -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "filename": "policy.pdf",
        "sha256": "abc123",
        "mime": "application/pdf",
        "size_bytes": 2048,
        "pages": 3,
        "chunks": 7,
        "status": "ready",
        "created_at": "2026-01-02T03:04:05Z",
        "tags": ["policy", "hr"],
    }


def _query_payload() -> dict[str, Any]:
    return {
        "answer": "Refunds are allowed within 30 days [1].",
        "citations": [
            {
                "index": 1,
                "chunk_id": "doc-1_c0",
                "doc_id": "doc-1",
                "filename": "policy.pdf",
                "page": 2,
                "quote": "Refunds are allowed within 30 days.",
            }
        ],
        "confidence": 0.82,
        "abstained": False,
        "validation": {"passed": True, "reasons": []},
        "trace_id": "trace-1",
        "latency_ms": 123.5,
    }


def test_health(client: NexoraClient) -> None:
    payload = {
        "status": "ok",
        "version": "0.1.0",
        "documents": 2,
        "chunks": 9,
        "embedder": "hash",
        "llm": {"primary": "mock", "available": ["mock"]},
    }
    with respx.mock(assert_all_called=True) as router:
        route = router.get(f"{BASE}/health").mock(return_value=httpx.Response(200, json=payload))
        assert client.health() == payload
        assert route.call_count == 1
        assert route.calls.last.request.method == "GET"


def test_system_info(client: NexoraClient) -> None:
    payload = {
        "app": "Nexora",
        "version": "0.1.0",
        "environment": "dev",
        "settings": {"max_upload_mb": 25},
        "providers": [
            {"name": "mock", "available": True, "healthy": True, "cooldown_remaining_s": 0}
        ],
        "index": {"chunks": 9, "documents": 2, "embedder": "hash", "fingerprint": "fp"},
        "storage": {"db_path": "data/nexora.db", "uploads": 2},
    }
    with respx.mock(assert_all_called=True) as router:
        route = router.get(f"{V1}/system/info").mock(return_value=httpx.Response(200, json=payload))
        info = client.system_info()
        assert isinstance(info, SystemInfo)
        assert info.app == "Nexora"
        assert info.settings == {"max_upload_mb": 25}
        assert info.providers[0]["name"] == "mock"
        assert route.call_count == 1


def test_system_stats(client: NexoraClient) -> None:
    payload = {
        "documents": {"total": 1, "ready": 1, "failed": 0, "processing": 0},
        "chunks": 7,
        "queries": {"total": 3, "abstained": 1, "abstain_rate": 0.33},
        "providers": {"mock": {"successes": 3, "failures": 0}},
    }
    with respx.mock(assert_all_called=True) as router:
        router.get(f"{V1}/system/stats").mock(return_value=httpx.Response(200, json=payload))
        assert client.system_stats() == payload


def test_list_documents(client: NexoraClient) -> None:
    with respx.mock(assert_all_called=True) as router:
        route = router.get(f"{V1}/documents").mock(
            return_value=httpx.Response(200, json={"items": [_document_payload()], "total": 1})
        )
        documents = client.list_documents()
        assert len(documents) == 1
        assert isinstance(documents[0], Document)
        assert documents[0].doc_id == "doc-1"
        assert documents[0].tags == ["policy", "hr"]
        assert route.call_count == 1


def test_get_document_and_delete_document(client: NexoraClient) -> None:
    with respx.mock(assert_all_called=True) as router:
        get_route = router.get(f"{V1}/documents/doc-1").mock(
            return_value=httpx.Response(200, json=_document_payload())
        )
        delete_route = router.delete(f"{V1}/documents/doc-1").mock(
            return_value=httpx.Response(200, json={"deleted": True, "doc_id": "doc-1"})
        )
        assert client.get_document("doc-1").filename == "policy.pdf"
        assert client.delete_document("doc-1") == {"deleted": True, "doc_id": "doc-1"}
        assert get_route.call_count == 1
        assert delete_route.call_count == 1
        assert delete_route.calls.last.request.method == "DELETE"


def test_document_ids_are_url_quoted(client: NexoraClient) -> None:
    with respx.mock(assert_all_called=True) as router:
        route = router.get(f"{V1}/documents/doc%2Fone").mock(
            return_value=httpx.Response(200, json=_document_payload())
        )
        client.get_document("doc/one")
        assert route.call_count == 1


def test_list_chunks(client: NexoraClient) -> None:
    chunks = [
        {
            "chunk_id": "doc-1_c0",
            "doc_id": "doc-1",
            "text": "Refunds within 30 days.",
            "page": 2,
            "section": "Refunds",
            "chunk_index": 0,
            "token_count": 12,
            "metadata": {},
        }
    ]
    with respx.mock(assert_all_called=True) as router:
        route = router.get(f"{V1}/documents/doc-1/chunks").mock(
            return_value=httpx.Response(200, json={"items": chunks, "total": 1})
        )
        assert client.list_chunks("doc-1") == chunks
        assert route.call_count == 1


def test_query_posts_body_and_parses_result(client: NexoraClient) -> None:
    payload = _query_payload()
    with respx.mock(assert_all_called=True) as router:
        route = router.post(f"{V1}/query").mock(return_value=httpx.Response(200, json=payload))
        result = client.query("What is the refund window?", top_k=6, doc_ids=["doc-1"])
        request = route.calls.last.request
        assert request.method == "POST"
        assert json.loads(request.content) == {
            "query": "What is the refund window?",
            "top_k": 6,
            "doc_ids": ["doc-1"],
        }
        assert isinstance(result, QueryResult)
        assert isinstance(result.citations[0], Citation)
        assert result.citations[0].page == 2
        assert result.confidence == 0.82
        assert result.trace_id == "trace-1"
        assert result.latency_ms == 123.5


def test_query_result_parses_degraded_signal_tolerantly() -> None:
    payload = _query_payload()
    assert QueryResult.from_dict(payload).degraded is False
    assert QueryResult.from_dict({**payload, "degraded": True}).degraded is True
    assert QueryResult.from_dict({"answer": "a"}).degraded is False


def test_query_allows_none_filters(client: NexoraClient) -> None:
    with respx.mock(assert_all_called=True) as router:
        route = router.post(f"{V1}/query").mock(
            return_value=httpx.Response(200, json=_query_payload())
        )
        client.query("hello")
        assert json.loads(route.calls.last.request.content) == {
            "query": "hello",
            "top_k": None,
            "doc_ids": None,
        }


def test_list_traces(client: NexoraClient) -> None:
    payload = {
        "items": [
            {
                "trace_id": "trace-1",
                "query": "Refunds?",
                "abstained": False,
                "confidence": 0.8,
                "latency_ms": 100.0,
                "provider": "mock",
                "model": "mock",
                "created_at": "2026-01-02T03:04:05Z",
            }
        ]
    }
    with respx.mock(assert_all_called=True) as router:
        route = router.get(f"{V1}/traces").mock(return_value=httpx.Response(200, json=payload))
        traces = client.list_traces(limit=5)
        assert isinstance(traces[0], TraceSummary)
        assert traces[0].trace_id == "trace-1"
        assert route.calls.last.request.url.params["limit"] == "5"


def test_get_trace(client: NexoraClient) -> None:
    payload = {
        "trace_id": "trace-1",
        "query": "Refunds?",
        "answer": "30 days [1].",
        "citations": [],
        "validation": {"passed": True},
        "graph": {"retrieve": {"duration_ms": 4.2, "status": "ok", "error": None}},
        "metrics": {"total_ms": 9},
        "created_at": "2026-01-02T03:04:05Z",
    }
    with respx.mock(assert_all_called=True) as router:
        route = router.get(f"{V1}/traces/trace-1").mock(
            return_value=httpx.Response(200, json=payload)
        )
        assert client.get_trace("trace-1") == payload
        assert route.call_count == 1


def test_evaluation_endpoints(client: NexoraClient) -> None:
    run = {
        "run_id": "run-1",
        "name": None,
        "dataset": "golden.jsonl",
        "cases": 12,
        "created_at": "2026-01-02T03:04:05Z",
        "duration_ms": 5000.0,
        "metrics": {"recall@k": 0.9},
    }
    with respx.mock(assert_all_called=True) as router:
        list_route = router.get(f"{V1}/evaluation/runs").mock(
            return_value=httpx.Response(200, json={"items": [run]})
        )
        start_route = router.post(f"{V1}/evaluation/run").mock(
            return_value=httpx.Response(202, json={"run_id": "run-1", "status": "running"})
        )
        detail_route = router.get(f"{V1}/evaluation/runs/run-1").mock(
            return_value=httpx.Response(200, json={**run, "status": "complete", "per_item": []})
        )
        listed = client.list_eval_runs()
        assert isinstance(listed[0], EvalRun)
        assert listed[0].cases == 12
        assert client.run_eval(name=None, limit=5) == {"run_id": "run-1", "status": "running"}
        assert json.loads(start_route.calls.last.request.content) == {
            "name": None,
            "limit": 5,
        }
        assert client.get_eval_run("run-1")["status"] == "complete"
        assert list_route.call_count == 1
        assert start_route.call_count == 1
        assert detail_route.call_count == 1


def test_upload_document_multipart_bytes(client: NexoraClient) -> None:
    with respx.mock(assert_all_called=True) as router:
        route = router.post(f"{V1}/documents").mock(
            return_value=httpx.Response(
                201,
                json={"document": _document_payload(), "dedupe": False, "chunks": 7},
            )
        )
        response = client.upload_document(b"%PDF-1.4 fake", "policy.pdf", ["hr", "policy"])
        request = route.calls.last.request
        assert request.method == "POST"
        assert request.headers["content-type"].startswith("multipart/form-data; boundary=")
        body = request.content
        assert b'name="file"; filename="policy.pdf"' in body
        assert b"%PDF-1.4 fake" in body
        assert b'name="tags"' in body
        assert b"hr,policy" in body
        assert response["dedupe"] is False
        assert response["chunks"] == 7


def test_upload_document_from_path_and_optional_tags(client: NexoraClient, tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("hello world", encoding="utf-8")
    with respx.mock(assert_all_called=True) as router:
        route = router.post(f"{V1}/documents").mock(
            return_value=httpx.Response(
                201, json={"document": _document_payload(), "dedupe": True, "chunks": 1}
            )
        )
        response = client.upload_document(path, tags="a,b")
        body = route.calls.last.request.content
        assert b'filename="notes.txt"' in body
        assert b"hello world" in body
        assert b"a,b" in body
        assert response["dedupe"] is True


def test_upload_document_omits_empty_tags(client: NexoraClient) -> None:
    with respx.mock(assert_all_called=True) as router:
        route = router.post(f"{V1}/documents").mock(
            return_value=httpx.Response(201, json={"document": _document_payload()})
        )
        client.upload_document(b"text", "notes.txt")
        assert b'name="tags"' not in route.calls.last.request.content


def test_error_envelope_is_parsed(client: NexoraClient) -> None:
    with respx.mock(assert_all_called=True) as router:
        router.post(f"{V1}/query").mock(
            return_value=httpx.Response(
                400,
                json={
                    "error": {
                        "code": "invalid_query",
                        "message": "Query is empty",
                        "details": {"field": "query"},
                    }
                },
            )
        )
        with pytest.raises(ApiError) as caught:
            client.query("")
        error = caught.value
        assert error.status_code == 400
        assert error.code == "invalid_query"
        assert error.message == "Query is empty"
        assert error.details == {"field": "query"}


def test_html_500_body_does_not_crash(client: NexoraClient) -> None:
    with respx.mock(assert_all_called=True) as router:
        router.get(f"{BASE}/health").mock(
            return_value=httpx.Response(500, text="<html><body>Boom</body></html>")
        )
        with pytest.raises(ApiError) as caught:
            client.health()
        error = caught.value
        assert error.status_code == 500
        assert error.code == "http_500"
        assert "Boom" in error.message
        assert error.details == {}


def test_fastapi_detail_envelope_is_supported(client: NexoraClient) -> None:
    with respx.mock(assert_all_called=True) as router:
        router.post(f"{V1}/query").mock(
            return_value=httpx.Response(422, json={"detail": "invalid input"})
        )
        with pytest.raises(ApiError) as caught:
            client.query("x")
        assert caught.value.code == "validation_error"
        assert "invalid input" in caught.value.message


def test_connection_error_maps_to_status_zero(client: NexoraClient) -> None:
    with respx.mock(assert_all_called=True) as router:
        route = router.get(f"{BASE}/health").mock(side_effect=httpx.ConnectError("refused"))
        with pytest.raises(ApiError) as caught:
            client.health()
        error = caught.value
        assert error.status_code == 0
        assert error.code == "connection_error"
        assert BASE in error.message
        assert "uvicorn" in error.message
        assert route.call_count == 2  # one retry on a GET


def test_get_retries_once_then_succeeds() -> None:
    sleeps: list[float] = []
    attempts = {"count": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise httpx.ConnectError("reset by peer")
        return httpx.Response(200, json={"status": "ok"})

    with (
        NexoraClient(BASE, sleep=sleeps.append) as client,
        respx.mock(assert_all_called=True) as router,
    ):
        route = router.get(f"{BASE}/health").mock(side_effect=handler)
        assert client.health() == {"status": "ok"}
        assert route.call_count == 2
    assert sleeps == [0.3]


def test_post_and_delete_are_never_retried(client: NexoraClient) -> None:
    with respx.mock(assert_all_called=True) as router:
        query_route = router.post(f"{V1}/query").mock(side_effect=httpx.ConnectError("refused"))
        delete_route = router.delete(f"{V1}/documents/doc-1").mock(
            side_effect=httpx.ConnectError("refused")
        )
        with pytest.raises(ApiError) as query_error:
            client.query("x")
        with pytest.raises(ApiError) as delete_error:
            client.delete_document("doc-1")
        assert query_error.value.status_code == 0
        assert delete_error.value.status_code == 0
        assert query_route.call_count == 1
        assert delete_route.call_count == 1


def test_from_dict_tolerates_missing_and_extra_fields() -> None:
    assert Document.from_dict({"doc_id": "d", "filename": "f", "future_field": 1}).chunks == 0
    assert Citation.from_dict({"index": "2", "quote": "q", "extra": True}).page is None
    result = QueryResult.from_dict({"answer": "a", "bogus": 3})
    assert result.citations == []
    assert result.confidence == 0.0
    assert result.degraded is False
    assert result.validation == {}
    assert SystemInfo.from_dict({}).providers == []
    assert TraceSummary.from_dict({"trace_id": "t"}).latency_ms == 0.0
    assert EvalRun.from_dict({"run_id": "r", "metrics": None}).metrics == {}


def test_wait_for_eval_completes(client: NexoraClient) -> None:
    with respx.mock(assert_all_called=True) as router:
        route = router.get(f"{V1}/evaluation/runs/run-1")
        states = iter(["running", "complete"])

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"run_id": "run-1", "status": next(states)})

        route.mock(side_effect=handler)
        result = client.wait_for_eval("run-1", poll_s=0.5, timeout_s=5)
        assert result["status"] == "complete"
        assert route.call_count == 2


def test_wait_for_eval_deadline_with_instant_sleeper() -> None:
    sleeps: list[float] = []
    with (
        NexoraClient(BASE, sleep=sleeps.append) as client,
        respx.mock(assert_all_called=True) as router,
    ):
        route = router.get(f"{V1}/evaluation/runs/run-1").mock(
            return_value=httpx.Response(200, json={"run_id": "run-1", "status": "running"})
        )
        with pytest.raises(ApiError) as caught:
            client.wait_for_eval("run-1", poll_s=0.5, timeout_s=1.0)
        error = caught.value
        assert error.status_code == 0
        assert error.code == "timeout"
        assert "run-1" in error.message
        assert route.call_count == 3
    assert sleeps == [0.5, 0.5]


def test_api_key_is_sent_as_bearer_header() -> None:
    with (
        NexoraClient(BASE, api_key="secret") as client,
        respx.mock(assert_all_called=True) as router,
    ):
        route = router.get(f"{BASE}/health").mock(
            return_value=httpx.Response(200, json={"status": "ok"})
        )
        client.health()
        assert route.calls.last.request.headers["authorization"] == "Bearer secret"
