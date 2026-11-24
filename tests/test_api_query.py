"""HTTP-level tests for querying and trace inspection."""

from __future__ import annotations

import pytest

from nexora.core.errors import ProviderUnavailableError

POLICY_TEXT = (
    b"Refund policy: Nexora returns refunds within 30 days of purchase. "
    b"To request a refund, contact support@example.com with your order number."
)
WARRANTY_TEXT = (
    b"Warranty policy: the standard warranty lasts 12 months for all registered "
    b"products and covers defects in materials and workmanship."
)


def _ingest(client, name: str, content: bytes) -> str:
    response = client.post("/api/v1/documents", files={"file": (name, content, "text/plain")})
    assert response.status_code == 201, response.text
    return response.json()["document"]["doc_id"]


@pytest.fixture
def api(api_client_factory):
    client, app = api_client_factory()
    return client, app


def test_query_shape_and_citations(api):
    client, _ = api
    _ingest(client, "policy.txt", POLICY_TEXT)
    response = client.post("/api/v1/query", json={"query": "What is the refund window?"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {
        "answer",
        "citations",
        "confidence",
        "abstained",
        "validation",
        "trace_id",
        "latency_ms",
        "degraded",  # additive field: false except on a provider-outage fallback
    }
    assert body["answer"]
    assert body["abstained"] is False
    assert body["citations"]
    assert body["trace_id"].startswith("tr_")
    assert body["confidence"] > 0
    assert body["latency_ms"] > 0
    assert set(body["validation"]) == {
        "passed",
        "citation_parse_ok",
        "quote_match_ratio",
        "unsupported_claim_ratio",
        "injection_detected",
        "reasons",
        # additive claim-support diagnostics from the paraphrase fallback
        "support_method_counts",
        "sentence_support",
    }
    assert set(body["citations"][0]) == {
        "index",
        "chunk_id",
        "doc_id",
        "filename",
        "page",
        "quote",
    }


def test_empty_query_422(api):
    client, _ = api
    response = client.post("/api/v1/query", json={"query": ""})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_whitespace_query_422(api):
    client, _ = api
    response = client.post("/api/v1/query", json={"query": "   \n\t  "})
    assert response.status_code == 422
    assert "query" in response.json()["error"]["message"].lower()


def test_overlong_query_422(api):
    client, _ = api
    response = client.post("/api/v1/query", json={"query": "x" * 4001})
    assert response.status_code == 422


def test_doc_ids_filter_is_respected(api):
    client, _ = api
    policy_id = _ingest(client, "policy.txt", POLICY_TEXT)
    _ingest(client, "warranty.txt", WARRANTY_TEXT)
    response = client.post("/api/v1/query", json={"query": "refund", "doc_ids": [policy_id]})
    assert response.status_code == 200
    citations = response.json()["citations"]
    assert citations
    assert {citation["doc_id"] for citation in citations} == {policy_id}


def test_unknown_doc_id_filter_abstains_without_500(api):
    client, _ = api
    _ingest(client, "policy.txt", POLICY_TEXT)
    response = client.post("/api/v1/query", json={"query": "refund", "doc_ids": ["doc_not_real"]})
    assert response.status_code == 200
    assert response.json()["abstained"] is True
    assert response.json()["citations"] == []


def test_provider_outage_is_200_abstention(api, monkeypatch):
    client, app = api
    state = app.state.nexora

    async def outage(_request):
        raise ProviderUnavailableError("all providers are down")

    # The graph normally degrades on its own. Forcing the exact failure here
    # proves the API converts a provider outage into the documented abstention
    # rather than a 5xx response.
    monkeypatch.setattr(state.graph, "answer", outage)
    response = client.post("/api/v1/query", json={"query": "refund"})
    assert response.status_code == 200
    body = response.json()
    assert body["abstained"] is True
    assert body["citations"] == []
    assert body["confidence"] == 0.0
    assert body["answer"]


def test_stream_flag_is_accepted_but_returns_complete_payload(api):
    client, _ = api
    _ingest(client, "policy.txt", POLICY_TEXT)
    response = client.post("/api/v1/query", json={"query": "refund", "stream": True, "top_k": 3})
    assert response.status_code == 200
    assert response.json()["answer"]


def test_query_persists_trace_and_lists_it(api):
    client, _ = api
    _ingest(client, "policy.txt", POLICY_TEXT)
    response = client.post("/api/v1/query", json={"query": "refund window"})
    trace_id = response.json()["trace_id"]
    listed = client.get("/api/v1/traces", params={"limit": 5, "offset": 0})
    assert listed.status_code == 200
    assert set(listed.json()) == {"items"}
    rows = [item for item in listed.json()["items"] if item["trace_id"] == trace_id]
    assert rows and rows[0]["query"] == "refund window"
    assert rows[0]["abstained"] is False
    assert set(rows[0]) == {
        "trace_id",
        "query",
        "abstained",
        "confidence",
        "latency_ms",
        "provider",
        "model",
        "created_at",
    }


def test_trace_detail_shape(api):
    client, _ = api
    _ingest(client, "policy.txt", POLICY_TEXT)
    trace_id = client.post("/api/v1/query", json={"query": "refund window"}).json()["trace_id"]
    response = client.get(f"/api/v1/traces/{trace_id}")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "trace_id",
        "query",
        "answer",
        "citations",
        "validation",
        "graph",
        "metrics",
        "created_at",
    }
    assert body["query"] == "refund window"
    assert body["answer"]
    assert isinstance(body["graph"], dict)
    assert isinstance(body["validation"], dict)
    assert body["trace_id"] == trace_id


def test_trace_detail_unknown_404(api):
    client, _ = api
    assert client.get("/api/v1/traces/tr_missing").status_code == 404
