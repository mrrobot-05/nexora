"""Shared, defensive pytest fixtures for Nexora.

Collection must never break because an optional dependency (PyMuPDF, python-docx,
FastAPI) is missing: those fixtures skip themselves instead of failing at import.
"""

from __future__ import annotations

import sys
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
