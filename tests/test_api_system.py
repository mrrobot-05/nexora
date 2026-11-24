"""HTTP-level tests for health, system info and aggregate statistics."""

from __future__ import annotations

import time

import pytest

POLICY_TEXT = (
    b"Refund policy: Nexora returns refunds within 30 days of purchase. "
    b"To request a refund, contact support@example.com with your order number."
)
SECRET = "super-secret-stage7-api-key"


@pytest.fixture
def api(api_client_factory):
    client, app = api_client_factory()
    return client, app


@pytest.fixture
def cheap_api(api_client_factory, minimal_api_state):
    client, app = api_client_factory(state=minimal_api_state())
    return client, app


def test_health_shape(cheap_api):
    client, _ = cheap_api
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"status", "version", "documents", "chunks", "embedder", "llm"}
    assert body["status"] == "ok"
    assert body["version"] == "0.1.0"
    assert body["documents"] == 0 and body["chunks"] == 0
    assert set(body["llm"]) == {"primary", "available"}
    assert "mock" in body["llm"]["available"]


def test_health_is_fast(cheap_api):
    client, _ = cheap_api
    started = time.perf_counter()
    assert client.get("/health").status_code == 200
    assert (time.perf_counter() - started) * 1000 < 300


def test_health_does_not_construct_embedder(cheap_api, monkeypatch):
    client, app = cheap_api

    def forbidden(*_args, **_kwargs):
        raise AssertionError("health must not load an embedder")

    monkeypatch.setattr("nexora.indexing.embeddings.get_embedder", forbidden)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["embedder"] == "hash"


def test_health_degraded_when_sqlite_unreadable(cheap_api, monkeypatch):
    client, app = cheap_api
    monkeypatch.setattr(app.state.nexora.repo, "health", lambda: {"ok": False})
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


def test_system_info_shape_and_key_redaction(api_settings_factory, api_client_factory):
    settings = api_settings_factory(gemini_api_key=SECRET)
    client, app = api_client_factory(settings=settings)
    response = client.get("/api/v1/system/info")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "app",
        "version",
        "environment",
        "settings",
        "providers",
        "index",
        "storage",
    }
    assert body["settings"]["gemini_api_key"] == "set"
    assert SECRET not in response.text
    assert set(body["index"]) == {"chunks", "documents", "embedder", "fingerprint"}
    assert set(body["storage"]) >= {"data_dir", "uploads_dir", "index_dir", "db_path"}


def test_system_info_providers_are_provider_status_shapes(api):
    client, _ = api
    providers = client.get("/api/v1/system/info").json()["providers"]
    assert providers
    assert all(
        set(item)
        == {
            "name",
            "available",
            "healthy",
            "cooldown_remaining_s",
            "failures",
            "successes",
        }
        for item in providers
    )
    assert any(item["name"] == "mock" and item["available"] for item in providers)


def test_system_stats_empty_shape(api):
    client, _ = api
    response = client.get("/api/v1/system/stats")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"documents", "chunks", "queries", "providers"}
    assert set(body["documents"]) == {"total", "ready", "failed", "processing"}
    assert set(body["queries"]) == {
        "total",
        "abstained",
        "abstain_rate",
        "p50_latency_ms",
        "p95_latency_ms",
        "avg_confidence",
    }
    assert body["queries"]["total"] == 0
    assert body["documents"]["total"] == 0


def test_system_stats_after_ingest_and_query(api):
    client, _ = api
    upload = client.post(
        "/api/v1/documents", files={"file": ("policy.txt", POLICY_TEXT, "text/plain")}
    )
    assert upload.status_code == 201
    assert client.post("/api/v1/query", json={"query": "refund"}).status_code == 200
    body = client.get("/api/v1/system/stats").json()
    assert body["documents"]["total"] == 1
    assert body["documents"]["ready"] == 1
    assert body["chunks"] >= 1
    assert body["queries"]["total"] == 1
    assert body["queries"]["abstained"] == 0
    assert body["queries"]["abstain_rate"] == 0.0
    assert body["queries"]["p95_latency_ms"] >= 0
