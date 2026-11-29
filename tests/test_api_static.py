"""Tests for the optional web SPA static mount in ``nexora.api.app``.

The SPA is mounted at ``/`` only when ``web/dist`` exists, and it is mounted
last so ``/health``, ``/docs``, ``/openapi.json`` and ``/api/*`` keep priority.
These tests point the app at a temporary dist (or a missing one) so they do not
depend on whether the real bundle has been built.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nexora.api import app as app_module


@pytest.fixture
def dist_with_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake ``web/dist`` containing an index document and one hashed asset."""
    dist = tmp_path / "dist"
    assets = dist / "assets"
    assets.mkdir(parents=True)
    (dist / "index.html").write_text(
        "<!doctype html><html><head><title>Nexora SPA</title></head>"
        '<body><script src="/assets/app.js"></script></body></html>',
        encoding="utf-8",
    )
    (assets / "app.js").write_text("console.log('spa');\n", encoding="utf-8")
    monkeypatch.setattr(app_module, "_WEB_DIST", dist)
    return dist


@pytest.fixture
def static_client(api_client_factory, minimal_api_state):
    """A cheap TestClient (repository only, no index/graph/model build)."""
    client, _app = api_client_factory(state=minimal_api_state())
    return client


def test_root_serves_index_html(dist_with_index, static_client):
    response = static_client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Nexora SPA" in response.text


def test_unknown_extensionless_path_falls_back_to_index(dist_with_index, static_client):
    response = static_client.get("/documents/doc_missing")
    assert response.status_code == 200
    assert "Nexora SPA" in response.text


def test_built_asset_is_served(dist_with_index, static_client):
    response = static_client.get("/assets/app.js")
    assert response.status_code == 200
    assert "console.log" in response.text


def test_missing_asset_does_not_fall_back_to_html(dist_with_index, static_client):
    response = static_client.get("/assets/missing.js")
    assert response.status_code == 404
    assert "Nexora SPA" not in response.text


def test_unrelated_unknown_path_keeps_api_404(dist_with_index, static_client):
    # Only the SPA's client-side routes get history fallback; an arbitrary
    # unknown path still goes through the normal JSON 404 envelope.
    response = static_client.get("/missing")
    assert response.status_code == 404


def test_api_routes_still_return_json(dist_with_index, static_client):
    response = static_client.get("/api/v1/documents")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert "items" in response.json()


def test_docs_openapi_and_health_still_work(dist_with_index, static_client):
    assert static_client.get("/docs").status_code == 200
    assert static_client.get("/openapi.json").status_code == 200
    assert static_client.get("/health").status_code in (200, 503)


def test_no_dist_app_starts_and_root_does_not_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api_client_factory, minimal_api_state
):
    monkeypatch.setattr(app_module, "_WEB_DIST", tmp_path / "absent-dist")
    client, app_obj = api_client_factory(state=minimal_api_state())

    assert app_obj.state.nexora is not None
    response = client.get("/")
    assert response.status_code != 500
    assert response.status_code == 404
    assert client.get("/api/v1/documents").status_code == 200
    assert client.get("/health").status_code in (200, 503)
