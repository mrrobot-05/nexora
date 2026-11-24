"""Shared, defensive pytest fixtures for Nexora.

Collection must never break because an optional dependency (PyMuPDF, python-docx,
FastAPI) is missing: those fixtures skip themselves instead of failing at import.
"""

from __future__ import annotations

import itertools
import sys
from contextlib import suppress
from pathlib import Path

import pytest

# Ensure `src` is importable even when pytest config is not picked up (e.g. IDE runs).
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nexora.config import get_settings, reset_settings_cache  # noqa: E402


@pytest.fixture
def tmp_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Settings whose data_dir is an isolated temp directory."""
    monkeypatch.setenv("NEXORA_DATA_DIR", str(tmp_path / "data"))
    reset_settings_cache()
    settings = get_settings()
    yield settings
    reset_settings_cache()


@pytest.fixture
def repo(tmp_path: Path):
    """A Repository backed by an isolated on-disk SQLite database."""

    from nexora.storage.db import init_db
    from nexora.storage.repository import Repository

    database = init_db(tmp_path / "nexora-test.db")
    try:
        yield Repository(database)
    finally:
        database.close()


@pytest.fixture
def sample_txt_file(tmp_path: Path) -> Path:
    path = tmp_path / "sample.txt"
    path.write_text(
        "Nexora returns refunds within 30 days.\n"
        "\n"
        "To request a refund, contact support@example.com.\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def sample_pdf_file(tmp_path: Path) -> Path:
    """Build a real two-page PDF with PyMuPDF, or skip if unavailable."""
    fitz = pytest.importorskip("fitz", reason="PyMuPDF (fitz) is not installed")
    path = tmp_path / "sample.pdf"
    doc = fitz.open()
    for page_no in (1, 2):
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            f"Page {page_no}: the warranty lasts 12 months.",
            fontsize=12,
        )
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def sample_docx_file(tmp_path: Path) -> Path:
    """Build a real DOCX with python-docx, or skip if unavailable."""
    docx = pytest.importorskip("docx", reason="python-docx is not installed")
    path = tmp_path / "sample.docx"
    doc = docx.Document()
    doc.add_heading("Support Policy", level=1)
    doc.add_paragraph("Support responses are provided within 24 hours.")
    doc.save(str(path))
    return path


@pytest.fixture
def client():
    """Placeholder API test client — skipped until stage 7 exposes an app object."""
    try:
        from nexora.api import app as app_module
    except Exception as exc:  # pragma: no cover - defensive during Stage 1
        pytest.skip(f"FastAPI app not importable yet: {exc}")
    app_obj = getattr(app_module, "app", None)
    if app_obj is None:
        pytest.skip("FastAPI app factory is a stage-7 stub; no ASGI app exposed yet")
    fastapi_testclient = pytest.importorskip(
        "fastapi.testclient", reason="fastapi is not installed"
    )
    return fastapi_testclient.TestClient(app_obj)


# --- Stage 7 API fixtures (additive; the fixtures above are unchanged) -----


@pytest.fixture
def api_settings_factory(tmp_path: Path):
    """Build isolated test-mode Settings; every call gets its own data dir."""
    from nexora.config import Settings

    counter = itertools.count()

    def make(**overrides):
        defaults = {
            "environment": "test",
            "data_dir": tmp_path / f"api-{next(counter)}",
            "embedding_backend": "hash",
            "llm_primary": "mock",
            "llm_fallback": ["mock"],
            "llm_cache_enabled": False,
            "rate_limit_per_minute": 100_000,
            "rate_limit_burst": 100_000,
            "cors_origins": ["http://localhost:8501"],
        }
        defaults.update(overrides)
        return Settings(**defaults)

    return make


@pytest.fixture
def minimal_api_state(api_settings_factory):
    """A cheap AppState with a repository but without indexes, graph or models."""
    from nexora.api.deps import AppState
    from nexora.core.security import RateLimiter
    from nexora.storage.db import init_db
    from nexora.storage.repository import Repository

    def make(**overrides):
        settings = api_settings_factory(**overrides)
        return AppState(
            settings=settings,
            repo=Repository(init_db(settings.db_path)),
            rate_limiter=RateLimiter(capacity=1_000_000, refill_per_sec=1_000_000),
        )

    return make


@pytest.fixture
def api_client_factory(api_settings_factory):
    """Return a factory creating (TestClient, app) pairs with real app state."""
    from fastapi.testclient import TestClient

    from nexora.api.app import create_app
    from nexora.api.deps import build_state, close_state

    created: list = []

    def make(
        *,
        settings=None,
        state=None,
        build: bool = True,
        raise_server_exceptions: bool = True,
        **overrides,
    ):
        cfg = settings or api_settings_factory(**overrides)
        app_state = state if state is not None else (build_state(cfg) if build else None)
        app_obj = create_app(settings=cfg, state=app_state)
        client = TestClient(app_obj, raise_server_exceptions=raise_server_exceptions)
        created.append((client, app_obj))
        return client, app_obj

    yield make

    for client, app_obj in reversed(created):
        with suppress(Exception):
            client.close()
        with suppress(Exception):
            close_state(app_obj.state.nexora)
