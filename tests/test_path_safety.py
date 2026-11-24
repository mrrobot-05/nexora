"""Path-safety regression tests: traversal, absolute/UNC paths, DOS devices.

``safe_path_join`` is the single implementation used by ingestion; these cases
pin both that helper and the end-to-end upload path.
"""

from __future__ import annotations

import pytest

from nexora.core.errors import SecurityError
from nexora.core.security import safe_path_join
from nexora.ingestion.pipeline import IngestionService

REJECTED_PARTS = (
    r"..\..\secrets.txt",
    r"C:\Windows\System32\drivers\etc\hosts",
    r"\\server\share\secret.txt",
    "CON",
    "nul.txt",
    "COM1",
)


@pytest.mark.parametrize("part", REJECTED_PARTS)
def test_safe_path_join_rejects_unsafe_parts(tmp_path, part: str) -> None:
    with pytest.raises(SecurityError):
        safe_path_join(tmp_path, part)


def test_safe_path_join_accepts_valid_nested_relative_path(tmp_path) -> None:
    target = safe_path_join(tmp_path, "uploads", "nested", "report.pdf")
    assert target.parent.name == "nested"
    assert target.is_relative_to(tmp_path.resolve())
    assert target.name == "report.pdf"


def test_ingestion_safe_join_delegates_to_shared_policy(tmp_settings, repo) -> None:
    """IngestionService._safe_join is now a thin wrapper, not a second policy."""

    from nexora.ingestion.pipeline import Indexer

    class _NoopIndexer(Indexer):
        def index_document(self, doc_id, chunks) -> None:
            return None

        def remove_document(self, doc_id) -> None:
            return None

    service = IngestionService(repo, _NoopIndexer(), tmp_settings)
    for part in ("../../escape.txt", "CON.pdf", r"C:\Windows\evil.pdf"):
        with pytest.raises(SecurityError):
            service._safe_join(tmp_settings.uploads_dir, part)

    stored = service._safe_join(tmp_settings.uploads_dir, "doc-1.pdf")
    assert stored.parent.resolve() == tmp_settings.uploads_dir.resolve()
    assert stored.name == "doc-1.pdf"


def test_api_upload_with_traversal_filename_lands_in_uploads_dir(api_client_factory) -> None:
    """A client-supplied ``../../evil.pdf`` must never write outside uploads."""

    fitz = pytest.importorskip("fitz", reason="PyMuPDF is required for the PDF upload test")
    client, app = api_client_factory()
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "Refunds are allowed within thirty days of purchase.")
    payload = document.tobytes()
    document.close()

    response = client.post(
        "/api/v1/documents",
        files={"file": ("../../evil.pdf", payload, "application/pdf")},
    )
    assert response.status_code == 201, response.text
    doc_id = response.json()["document"]["doc_id"]

    uploads = app.state.nexora.settings.uploads_dir.resolve()
    stored = list(uploads.iterdir())
    assert len(stored) == 1
    assert stored[0].parent == uploads
    assert stored[0].name == f"{doc_id}.pdf"
    # The traversal components never became directories on disk.
    assert not (uploads.parent / "evil.pdf").exists()
