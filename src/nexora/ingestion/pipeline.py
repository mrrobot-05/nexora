"""Ingestion orchestration: validate → dedupe → load → chunk → persist → index.

The service is dependency-injected and deliberately has **no** indexing/Chroma
import at module import time: stage 4 supplies an object implementing ``Indexer``.
"""

from __future__ import annotations

import shutil
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from nexora.config import Settings
from nexora.core.errors import (
    IngestionError,
    NexoraError,
    PayloadTooLargeError,
    SecurityError,
    UnsupportedFileError,
)
from nexora.core.ids import new_doc_id, sha256_file
from nexora.core.security import safe_path_join
from nexora.models import Chunk, DocumentMeta
from nexora.storage.repository import Repository

from .chunking import chunk_document
from .loaders import detect_mime, load_document


@runtime_checkable
class Indexer(Protocol):
    """Interface the ingestion pipeline calls after chunks are persisted."""

    def index_document(self, doc_id: str, chunks: list[Chunk]) -> None:
        """Replace/add all chunks for ``doc_id`` in the downstream indexes."""
        ...

    def remove_document(self, doc_id: str) -> None:
        """Remove all index entries belonging to ``doc_id`` (no-op if absent)."""
        ...


@dataclass
class IngestResult:
    """Outcome of one ingestion attempt (including dedupe hits)."""

    document: DocumentMeta
    dedupe: bool
    chunks: list[Chunk] = field(default_factory=list)


def _sanitize_filename(name: str) -> str:
    """Keep only a printable basename; path components never survive."""

    base = Path(name).name.replace("\\", "/").split("/")[-1]
    cleaned = "".join(char for char in base if ord(char) >= 32 and ord(char) != 127).strip()
    return (cleaned or "document")[:200]


class IngestionService:
    """Coordinate storage, loaders, chunking and an injected indexer."""

    def __init__(self, repo: Repository, indexer: Indexer, settings: Settings) -> None:
        self.repo = repo
        self.indexer = indexer
        self.settings = settings

    def _safe_join(self, base: Path, name: str) -> Path:
        """Resolve ``base / name`` using the single shared path policy.

        Delegates to :func:`nexora.core.security.safe_path_join` so traversal,
        absolute/UNC paths, symlink escapes and Windows reserved device names
        are all rejected in one place.  Valid uploads still land under ``base``
        (the configured uploads directory).
        """

        try:
            return safe_path_join(base, name)
        except SecurityError as exc:
            raise SecurityError(
                "path outside the uploads directory is not permitted",
                details={"filename": name, **exc.details},
            ) from exc

    def _validate_file(self, path: Path) -> tuple[int, str, str]:
        file_path = Path(path)
        if not file_path.is_file():
            raise UnsupportedFileError(
                f"not a readable file: {file_path.name}",
                details={"filename": file_path.name},
            )
        size = file_path.stat().st_size
        if size > self.settings.max_upload_mb * 1024 * 1024:
            raise PayloadTooLargeError(
                "file exceeds the configured upload size limit",
                details={"size_bytes": size, "limit_mb": self.settings.max_upload_mb},
            )
        if size == 0:
            raise IngestionError("file is empty", details={"filename": file_path.name})
        extension = file_path.suffix.lower()
        allowed = {item.lower() for item in self.settings.allowed_extensions}
        if extension not in allowed:
            raise UnsupportedFileError(
                f"unsupported file extension: {extension or '(none)'}",
                details={"extension": extension},
            )
        return size, extension, detect_mime(file_path)

    @staticmethod
    def _discard_upload(stored_path: Path) -> None:
        """Best-effort removal of a partial upload; never masks the real error.

        Windows may keep a file handle open when a parser fails mid-open, so
        ``PermissionError`` is explicitly tolerated here.
        """

        with suppress(OSError):  # platform/filesystem dependent (Windows handles)
            stored_path.unlink(missing_ok=True)

    def _mark_failed(self, doc_id: str) -> None:
        """Best-effort failure bookkeeping; never masks the original error."""

        with suppress(Exception):  # pragma: no cover - only on a broken DB
            self.repo.update_document_status(
                doc_id, "failed", error="ingestion failed", chunk_count=0
            )
        with suppress(Exception):  # pragma: no cover - best-effort index rollback
            self.indexer.remove_document(doc_id)

    def ingest_path(self, path: Path, *, tags: list[str] | None = None) -> IngestResult:
        """Validate and ingest a local file, returning metadata and dedupe flag."""

        source = Path(path)
        size, extension, mime = self._validate_file(source)
        filename = _sanitize_filename(source.name)
        sha = sha256_file(source)

        existing = self.repo.get_document_by_sha(sha)
        if existing is not None:
            return IngestResult(document=existing, dedupe=True)

        doc_id = new_doc_id()
        stored_path = self._safe_join(self.settings.uploads_dir, f"{doc_id}{extension}")
        meta = DocumentMeta(
            doc_id=doc_id,
            filename=filename,
            sha256=sha,
            mime=mime,
            size_bytes=size,
            pages=0,
            chunks=0,
            status="processing",
            created_at=datetime.now(UTC),
            tags=list(tags or []),
        )
        self.repo.create_document(meta)

        try:
            shutil.copyfile(source, stored_path)
            loaded = load_document(stored_path, mime)
            chunks = chunk_document(
                loaded,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
                min_chunk_chars=self.settings.min_chunk_chars,
                doc_id=doc_id,
            )
            self.repo.add_chunks(chunks)
            self.indexer.index_document(doc_id, chunks)
        except NexoraError:
            self._mark_failed(doc_id)
            self._discard_upload(stored_path)
            raise
        except Exception as exc:
            self._mark_failed(doc_id)
            self._discard_upload(stored_path)
            raise IngestionError(
                "ingestion failed",
                details={"error": str(exc)[:500], "filename": filename},
            ) from exc

        ready = self.repo.update_document_status(
            doc_id,
            "ready",
            pages=len(loaded.pages),
            chunk_count=len(chunks),
        )
        return IngestResult(document=ready, dedupe=False, chunks=chunks)

    def ingest(self, path: Path, tags: list[str] | None = None) -> IngestResult:
        """Backwards-compatible alias for :meth:`ingest_path`."""

        return self.ingest_path(path, tags=tags)

    def delete_document(self, doc_id: str) -> bool:
        """Remove chunks, the stored upload file and index entries for a document."""

        document = self.repo.get_document(doc_id)
        try:
            self.indexer.remove_document(doc_id)
        except NexoraError:
            raise
        except Exception as exc:
            raise IngestionError(
                "failed to remove document from the index",
                details={"error": str(exc)[:500]},
            ) from exc
        self.repo.delete_document(doc_id)
        extension = Path(document.filename).suffix.lower()
        stored_path = self._safe_join(self.settings.uploads_dir, f"{doc_id}{extension}")
        self._discard_upload(stored_path)
        return True
