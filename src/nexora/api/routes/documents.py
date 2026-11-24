"""Routes: upload, list, get, delete and inspect documents.

POST /documents (multipart), GET /documents, GET /documents/{doc_id},
DELETE /documents/{doc_id} and GET /documents/{doc_id}/chunks. Uploads are
streamed to a temporary file so no unbounded request body is held in memory.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, Query, Request, Response, UploadFile

from nexora.api.deps import get_indexer, get_repo, get_settings_dep
from nexora.api.schemas import (
    ChunkListResponse,
    DeleteResponse,
    DocumentListResponse,
    DocumentMeta,
    UploadResponse,
)
from nexora.core.errors import PayloadTooLargeError, ValidationError
from nexora.core.security import sanitize_filename, validate_upload
from nexora.ingestion.pipeline import IngestionService
from nexora.models import DocumentStatus

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])

_CHUNK_SIZE = 64 * 1024


def _service(request: Request) -> IngestionService:
    settings = get_settings_dep(request)
    return IngestionService(get_repo(request), get_indexer(request), settings)


def _parse_tags(raw: str | None) -> list[str]:
    return [part.strip() for part in (raw or "").split(",") if part.strip()]


@router.post("", response_model=UploadResponse, status_code=201, summary="Upload a document")
async def upload_document(
    request: Request,
    response: Response,
    file: Annotated[UploadFile, File(description="PDF, DOCX, TXT, MD or HTML file")],
    tags: Annotated[str | None, Form(description="Comma-separated tags")] = None,
) -> UploadResponse:
    """Stream, validate, ingest and index one uploaded file."""
    settings = get_settings_dep(request)
    limit = int(settings.max_upload_mb) * 1024 * 1024
    declared_length = request.headers.get("content-length")
    if declared_length and declared_length.isdigit() and int(declared_length) > limit:
        raise PayloadTooLargeError(
            "file exceeds the configured upload size limit",
            details={"size_bytes": int(declared_length), "limit_mb": settings.max_upload_mb},
        )

    safe_name = sanitize_filename(file.filename or "upload")
    workdir = Path(tempfile.mkdtemp(prefix="nexora-upload-"))
    temp_path = workdir / safe_name
    size = 0
    head = b""
    try:
        with temp_path.open("wb") as sink:
            while True:
                block = await file.read(_CHUNK_SIZE)
                if not block:
                    break
                if size + len(block) > limit:
                    raise PayloadTooLargeError(
                        "file exceeds the configured upload size limit",
                        details={
                            "size_bytes": size + len(block),
                            "limit_mb": settings.max_upload_mb,
                        },
                    )
                if len(head) < 4096:
                    head += block[: 4096 - len(head)]
                sink.write(block)
                size += len(block)

        if size == 0:
            raise ValidationError("file is empty", details={"filename": safe_name})

        # Content sniffing uses the captured magic bytes. The declared MIME is
        # deliberately not trusted: clients commonly send octet-stream for PDFs.
        validate_upload(safe_name, size, settings=settings, content=head)

        result = _service(request).ingest_path(temp_path, tags=_parse_tags(tags))
        response.status_code = 200 if result.dedupe else 201
        return UploadResponse(
            document=result.document,
            dedupe=result.dedupe,
            chunks=len(result.chunks),
        )
    finally:
        await file.close()
        shutil.rmtree(workdir, ignore_errors=True)


@router.get("", response_model=DocumentListResponse, summary="List documents")
def list_documents(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: Annotated[DocumentStatus | None, Query()] = None,
) -> DocumentListResponse:
    repo = get_repo(request)
    items = repo.list_documents(status=status, limit=limit, offset=offset)
    stats = repo.document_stats()
    total = (
        int(stats["by_status"].get(status, 0)) if status is not None else int(stats["documents"])
    )
    return DocumentListResponse(items=items, total=total, limit=limit, offset=offset)


@router.get("/{doc_id}", response_model=DocumentMeta, summary="Get document metadata")
def get_document(doc_id: str, request: Request) -> DocumentMeta:
    return get_repo(request).get_document(doc_id)


@router.delete("/{doc_id}", response_model=DeleteResponse, summary="Delete a document")
def delete_document(doc_id: str, request: Request) -> DeleteResponse:
    _service(request).delete_document(doc_id)
    return DeleteResponse(deleted=True, doc_id=doc_id)


@router.get(
    "/{doc_id}/chunks", response_model=ChunkListResponse, summary="List a document's chunks"
)
def list_chunks(
    doc_id: str,
    request: Request,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ChunkListResponse:
    repo = get_repo(request)
    repo.get_document(doc_id)  # 404 for unknown ids
    chunks = repo.get_chunks(doc_id)
    return ChunkListResponse(items=chunks[offset : offset + limit], total=len(chunks))
