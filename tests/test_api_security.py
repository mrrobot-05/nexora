"""Security middleware, error-envelope and rate-limit tests."""

from __future__ import annotations

import pytest

from nexora.core.security import RateLimiter


@pytest.fixture
def api(api_client_factory):
    client, app = api_client_factory()
    return client, app


@pytest.fixture
def cheap_api(api_client_factory, minimal_api_state):
    client, app = api_client_factory(state=minimal_api_state())
    return client, app


def test_request_id_is_echoed(cheap_api):
    client, _ = cheap_api
    response = client.get("/health", headers={"X-Request-ID": "client-123"})
    assert response.headers["X-Request-ID"] == "client-123"


def test_request_id_is_generated(cheap_api):
    client, _ = cheap_api
    first = client.get("/health")
    second = client.get("/health")
    assert first.headers["X-Request-ID"]
    assert second.headers["X-Request-ID"]
    assert first.headers["X-Request-ID"] != second.headers["X-Request-ID"]


def test_malformed_request_id_is_replaced(cheap_api):
    client, _ = cheap_api
    response = client.get("/health", headers={"X-Request-ID": "x" * 300})
    assert len(response.headers["X-Request-ID"]) < 300
    assert response.headers["X-Request-ID"] != "x" * 300


def test_process_time_header_present(cheap_api):
    client, _ = cheap_api
    response = client.get("/health")
    assert float(response.headers["X-Process-Time-Ms"]) >= 0


def test_security_headers_present(cheap_api):
    client, _ = cheap_api
    response = client.get("/health")
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "no-referrer"
    assert "default-src 'none'" in response.headers["content-security-policy"]


def test_csp_exempt_for_swagger_docs(cheap_api):
    client, _ = cheap_api
    response = client.get("/docs")
    assert response.status_code == 200
    assert "content-security-policy" not in response.headers
    assert response.headers["X-Frame-Options"] == "DENY"


def test_csp_present_on_api_paths(cheap_api):
    client, _ = cheap_api
    assert "content-security-policy" in client.get("/api/v1/system/info").headers


def test_404_error_envelope_shape(cheap_api):
    client, _ = cheap_api
    response = client.get("/api/v1/documents/nope")
    assert response.status_code == 404
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "details"}
    assert body["error"]["code"] == "not_found"
    assert body["error"]["message"]


def test_422_error_envelope_has_no_internal_repr(cheap_api):
    client, _ = cheap_api
    response = client.post("/api/v1/query", json={"query": ""})
    assert response.status_code == 422
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == "validation_error"
    assert "input" not in str(body)
    assert body["error"]["details"]["errors"]


def test_rate_limit_returns_429_with_retry_after(api, monkeypatch):
    client, app = api
    monkeypatch.setattr(
        app.state.nexora, "rate_limiter", RateLimiter(capacity=1, refill_per_sec=0.0)
    )
    assert client.post("/api/v1/query", json={"query": "refund"}).status_code == 200
    limited = client.post("/api/v1/query", json={"query": "refund"})
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.json()["error"]["code"] == "rate_limited"
    assert client.get("/api/v1/traces").status_code == 200


def test_rate_limit_does_not_apply_to_reads(api, monkeypatch):
    client, app = api
    monkeypatch.setattr(
        app.state.nexora, "rate_limiter", RateLimiter(capacity=1, refill_per_sec=0.0)
    )
    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/documents").status_code == 200


def test_oversized_body_rejected_by_middleware(api_client_factory):
    client, _ = api_client_factory(max_upload_mb=1)
    response = client.post("/api/v1/query", json={"query": "x" * (3 * 1024 * 1024)})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"
    assert response.headers["X-Request-ID"]


def test_forced_500_has_no_stack_trace(api_client_factory, monkeypatch):
    client, app = api_client_factory(raise_server_exceptions=False)

    async def explode(_request):
        raise RuntimeError("internal-database-password-should-not-leak")

    monkeypatch.setattr(app.state.nexora.graph, "answer", explode)
    response = client.post("/api/v1/query", json={"query": "refund"})
    assert response.status_code == 500
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == "internal_error"
    assert "Traceback" not in response.text
    assert "internal-database-password-should-not-leak" not in response.text
    assert body["error"]["details"]["request_id"]


def test_cors_preflight_allowed_for_configured_origin(cheap_api):
    client, _ = cheap_api
    response = client.options(
        "/api/v1/query",
        headers={
            "Origin": "http://localhost:8501",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["Access-Control-Allow-Origin"] == "http://localhost:8501"


def test_cors_preflight_denied_for_other_origin(cheap_api):
    client, _ = cheap_api
    response = client.options(
        "/api/v1/query",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 400
    assert "Access-Control-Allow-Origin" not in response.headers


def test_security_headers_on_error_responses(cheap_api):
    client, _ = cheap_api
    response = client.get("/missing")
    assert response.status_code == 404
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Request-ID"]


def test_html_document_gets_self_only_csp():
    # The middleware sees the response content-type at http.response.start, so
    # a real HTMLResponse is the narrowest way to pin the SPA document policy.
    from fastapi.testclient import TestClient
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.responses import HTMLResponse
    from starlette.routing import Route

    from nexora.api.middleware import _CSP_DOCUMENT, SecurityHeadersMiddleware

    async def spa_page(_request):
        return HTMLResponse("<!doctype html><html><body>SPA</body></html>")

    app = Starlette(
        routes=[Route("/", spa_page)], middleware=[Middleware(SecurityHeadersMiddleware)]
    )
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    csp = response.headers["content-security-policy"]
    assert csp == _CSP_DOCUMENT
    assert "script-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "sandbox" not in csp
    assert "default-src 'none'" not in csp
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "no-referrer"


def test_json_endpoints_keep_strict_csp(cheap_api):
    client, _ = cheap_api
    for path in ("/health", "/api/v1/system/info"):
        response = client.get(path)
        assert response.status_code in (200, 503)
        assert response.headers["content-type"].startswith("application/json")
        csp = response.headers["content-security-policy"]
        assert "default-src 'none'" in csp
        assert "sandbox" in csp
        assert "script-src 'self'" not in csp
