"""End-to-end tests for the dependency-injected ingestion pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from nexora.core.errors import (
    IngestionError,
    NotFoundError,
    PayloadTooLargeError,
    SecurityError,
    UnsupportedFileError,
)
from nexora.ingestion.pipeline import Indexer, IngestionService
from nexora.models import Chunk
from nexora.storage.repository import Repository


class FakeIndexer:
    """Deterministic in-memory indexer used as a stage-4 stand-in."""

    def __init__(self) -> None:
        self.indexed: list[tuple[str, list[Chunk]]] = []
        self.removed: list[str] = []
        self.fail_index = False

    def index_document(self, doc_id: str, chunks: list[Chunk]) -> None:
        if self.fail_index:
            raise RuntimeError("index backend is down")
        self.indexed.append((doc_id, list(chunks)))

    def remove_document(self, doc_id: str) -> None:
        self.removed.append(doc_id)


@pytest.fixture
def indexer() -> FakeIndexer:
    return FakeIndexer()


@pytest.fixture
def service(repo: Repository, tmp_settings, indexer: FakeIndexer) -> IngestionService:
    return IngestionService(repo, indexer, tmp_settings)


def test_indexer_protocol_is_satisfied_by_fake(indexer: FakeIndexer) -> None:
    assert isinstance(indexer, Indexer)


def test_ingest_text_persists_document_chunks_file_and_index(
    service: IngestionService,
    repo: Repository,
    tmp_settings,
    indexer: FakeIndexer,
    sample_txt_file: Path,
) -> None:
    result = service.ingest_path(sample_txt_file, tags=["policy"])
    assert result.dedupe is False
    assert result.document.status == "ready"
    assert result.document.pages == 1
    assert result.document.chunks == len(result.chunks) > 0
    assert result.document.tags == ["policy"]

    doc_id = result.document.doc_id
    assert repo.get_document(doc_id) == result.document
    assert repo.get_chunks(doc_id) == result.chunks
    upload = tmp_settings.uploads_dir / f"{doc_id}.txt"
    assert upload.is_file()
    assert upload.read_bytes() == sample_txt_file.read_bytes()
    assert [item[0] for item in indexer.indexed] == [doc_id]


def test_reingesting_the_same_bytes_dedupes(
    service: IngestionService,
    repo: Repository,
    indexer: FakeIndexer,
    sample_txt_file: Path,
) -> None:
    first = service.ingest_path(sample_txt_file)
    second = service.ingest_path(sample_txt_file)
    assert second.dedupe is True
    assert second.document.doc_id == first.document.doc_id
    assert second.chunks == []
    assert len(indexer.indexed) == 1
    assert repo.count_chunks() == len(first.chunks)


def test_corrupt_pdf_marks_document_failed(
    service: IngestionService,
    repo: Repository,
    indexer: FakeIndexer,
    tmp_path: Path,
) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4\nthis is not a valid PDF body")
    with pytest.raises(IngestionError):
        service.ingest_path(bad)

    failed = [doc for doc in repo.list_documents(status="failed")]
    assert len(failed) == 1
    row = repo.db.connection.execute(
        "SELECT error FROM documents WHERE doc_id = ?", (failed[0].doc_id,)
    ).fetchone()
    assert row["error"]
    assert repo.count_chunks() == 0
    assert len(indexer.removed) == 1


def test_index_failure_marks_document_failed(
    service: IngestionService,
    repo: Repository,
    indexer: FakeIndexer,
    sample_txt_file: Path,
) -> None:
    indexer.fail_index = True
    with pytest.raises(IngestionError):
        service.ingest_path(sample_txt_file)
    assert len(repo.list_documents(status="failed")) == 1


def test_delete_document_removes_storage_chunks_and_index(
    service: IngestionService,
    repo: Repository,
    tmp_settings,
    indexer: FakeIndexer,
    sample_txt_file: Path,
) -> None:
    result = service.ingest_path(sample_txt_file)
    doc_id = result.document.doc_id
    upload = tmp_settings.uploads_dir / f"{doc_id}.txt"
    assert upload.exists()

    assert service.delete_document(doc_id) is True
    assert not upload.exists()
    assert repo.count_chunks() == 0
    assert doc_id in indexer.removed
    with pytest.raises(NotFoundError):
        repo.get_document(doc_id)


def test_path_traversal_is_rejected(service: IngestionService, tmp_settings) -> None:
    with pytest.raises(SecurityError):
        service._safe_join(tmp_settings.uploads_dir, "../escape.txt")
    with pytest.raises(SecurityError):
        service._safe_join(tmp_settings.uploads_dir, str(tmp_settings.data_dir / "escape.txt"))


def test_upload_validation_rejects_size_and_extension(
    service: IngestionService, tmp_settings, sample_txt_file: Path, tmp_path: Path
) -> None:
    tmp_settings.max_upload_mb = 0
    with pytest.raises(PayloadTooLargeError):
        service.ingest_path(sample_txt_file)
    tmp_settings.max_upload_mb = 25

    csv = tmp_path / "data.csv"
    csv.write_text("a,b\n1,2", encoding="utf-8")
    with pytest.raises(UnsupportedFileError):
        service.ingest_path(csv)
