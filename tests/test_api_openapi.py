"""OpenAPI contract tests for the documented v1 surface."""

from __future__ import annotations

import pytest

EXPECTED_PATHS = {
    "/health",
    "/api/v1/documents",
    "/api/v1/documents/{doc_id}",
    "/api/v1/documents/{doc_id}/chunks",
    "/api/v1/query",
    "/api/v1/traces",
    "/api/v1/traces/{trace_id}",
    "/api/v1/system/info",
    "/api/v1/system/stats",
}


@pytest.fixture(scope="module")
def schema():
    from nexora.api.app import app

    return app.openapi()


def test_openapi_document_is_valid(schema):
    assert schema["openapi"].startswith("3.")
    assert schema["info"]["title"] == "Nexora API"
    assert schema["info"]["version"] == "0.1.0"
    assert schema["paths"]


def test_all_documented_paths_exist(schema):
    assert set(schema["paths"]) >= EXPECTED_PATHS


def test_every_route_has_a_summary(schema):
    for path, operations in schema["paths"].items():
        if path.startswith("/api/v1/evaluation"):  # owned by another stage
            continue
        for method, operation in operations.items():
            assert operation.get("summary"), f"{method.upper()} {path} has no summary"


def test_query_request_schema_fields(schema):
    properties = schema["components"]["schemas"]["QueryRequest"]["properties"]
    assert set(properties) == {"query", "top_k", "doc_ids", "stream"}
    assert properties["query"]["minLength"] == 1
    assert properties["query"]["maxLength"] == 4000


def test_docs_and_openapi_are_served(api_client_factory, minimal_api_state):
    client, _ = api_client_factory(state=minimal_api_state())
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200
