"""Synchronous data access layer for documents, chunks, traces and eval runs.

Every method takes a :class:`nexora.storage.db.Database` and returns frozen
contract models (``Chunk``, ``DocumentMeta``) or plain JSON-ready dictionaries.
Dict/list fields are serialized explicitly; SQLite errors are translated to
``NexoraError`` so callers never see raw driver exceptions.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from nexora.core.errors import NexoraError, NotFoundError
from nexora.core.ids import new_trace_id
from nexora.models import Chunk, DocumentMeta, DocumentStatus
from nexora.storage.db import SCHEMA_VERSION, Database

_DOCUMENT_STATUSES: tuple[str, ...] = ("pending", "processing", "ready", "failed")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _dumps(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise NexoraError(
            "value is not JSON-serializable",
            code="storage_error",
            details={"error": str(exc)},
        ) from exc


def _loads(value: str | None, default: Any) -> Any:
    if value is None or value == "":
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError) as exc:
        raise NexoraError(
            "stored JSON value is corrupt",
            code="storage_error",
            details={"error": str(exc)},
        ) from exc


def _storage_error(operation: str, exc: Exception) -> NexoraError:
    return NexoraError(
        f"database {operation} failed",
        code="storage_error",
        details={"error": str(exc)},
    )


def _row_to_meta(row: sqlite3.Row) -> DocumentMeta:
    return DocumentMeta.model_validate(
        {
            "doc_id": row["doc_id"],
            "filename": row["filename"],
            "sha256": row["sha256"],
            "mime": row["mime"],
            "size_bytes": row["size_bytes"],
            "pages": row["pages"],
            "chunks": row["chunk_count"],
            "status": row["status"],
            "created_at": row["created_at"],
            "tags": _loads(row["tags"], []),
        }
    )


def _row_to_chunk(row: sqlite3.Row) -> Chunk:
    return Chunk.model_validate(
        {
            "chunk_id": row["chunk_id"],
            "doc_id": row["doc_id"],
            "text": row["text"],
            "page": row["page"],
            "section": row["section"],
            "chunk_index": row["chunk_index"],
            "token_count": row["token_count"],
            "metadata": _loads(row["metadata"], {}),
        }
    )


def _row_to_trace(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "trace_id": row["trace_id"],
        "query": row["query"],
        "answer": row["answer"],
        "abstained": bool(row["abstained"]),
        "confidence": row["confidence"],
        "latency_ms": row["latency_ms"],
        "provider": row["provider"],
        "model": row["model"],
        "retrieved_count": row["retrieved_count"],
        "validation": _loads(row["validation"], {}),
        "graph_trace": _loads(row["graph_trace"], {}),
        "created_at": row["created_at"],
    }


def _row_to_eval(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "run_id": row["run_id"],
        "name": row["name"],
        "dataset": row["dataset"],
        "config": _loads(row["config"], {}),
        "metrics": _loads(row["metrics"], {}),
        "per_item": _loads(row["per_item"], []),
        "created_at": row["created_at"],
        "duration_ms": row["duration_ms"],
    }


class Repository:
    """Data access object bound to a single :class:`Database`."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # --- documents --------------------------------------------------------
    def create_document(self, meta: DocumentMeta) -> DocumentMeta:
        """Insert a document row and return the stored model."""

        try:
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, filename, sha256, mime, size_bytes, pages,
                        chunk_count, status, error, tags, created_at, updated_at,
                        indexed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        meta.doc_id,
                        meta.filename,
                        meta.sha256,
                        meta.mime,
                        meta.size_bytes,
                        meta.pages,
                        meta.chunks,
                        meta.status,
                        None,
                        _dumps(meta.tags),
                        meta.created_at.isoformat(),
                        _now(),
                        None,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise NexoraError(
                "a document with this id or sha256 already exists",
                code="duplicate_document",
                details={"error": str(exc)},
            ) from exc
        except (sqlite3.Error, NexoraError) as exc:
            if isinstance(exc, NexoraError):
                raise
            raise _storage_error("insert", exc) from exc
        return meta

    def get_document(self, doc_id: str) -> DocumentMeta:
        """Return a document by id or raise ``NotFoundError``."""

        try:
            row = self.db.connection.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        except sqlite3.Error as exc:
            raise _storage_error("read", exc) from exc
        if row is None:
            raise NotFoundError(
                f"document {doc_id} not found", details={"doc_id": doc_id}
            )
        return _row_to_meta(row)

    def get_document_by_sha(self, sha256: str) -> DocumentMeta | None:
        """Return an already-ingested document with this digest, if any."""

        try:
            row = self.db.connection.execute(
                "SELECT * FROM documents WHERE sha256 = ?", (sha256,)
            ).fetchone()
        except sqlite3.Error as exc:
            raise _storage_error("read", exc) from exc
        return None if row is None else _row_to_meta(row)

    def list_documents(
        self,
        status: DocumentStatus | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DocumentMeta]:
        """List documents, newest first, optionally filtered by status."""

        sql = "SELECT * FROM documents"
        params: list[Any] = []
        if status is not None:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY created_at DESC, doc_id ASC LIMIT ? OFFSET ?"
        params.extend((limit, offset))
        try:
            rows = self.db.connection.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            raise _storage_error("read", exc) from exc
        return [_row_to_meta(row) for row in rows]

    def update_document_status(
        self,
        doc_id: str,
        status: DocumentStatus,
        *,
        error: str | None = None,
        pages: int | None = None,
        chunk_count: int | None = None,
    ) -> DocumentMeta:
        """Update status and optional progress fields; return the new row."""

        assignments = ["status = ?", "updated_at = ?", "error = ?"]
        values: list[Any] = [status, _now(), error]
        if pages is not None:
            assignments.append("pages = ?")
            values.append(pages)
        if chunk_count is not None:
            assignments.append("chunk_count = ?")
            values.append(chunk_count)
        if status == "ready":
            assignments.append("indexed_at = ?")
            values.append(_now())
        values.append(doc_id)
        sql = f"UPDATE documents SET {', '.join(assignments)} WHERE doc_id = ?"
        try:
            with self.db.transaction() as conn:
                cursor = conn.execute(sql, values)
                if cursor.rowcount == 0:
                    raise NotFoundError(
                        f"document {doc_id} not found", details={"doc_id": doc_id}
                    )
                row = conn.execute(
                    "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
                ).fetchone()
        except sqlite3.Error as exc:
            raise _storage_error("update", exc) from exc
        assert row is not None  # the UPDATE above succeeded
        return _row_to_meta(row)

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and (via ON DELETE CASCADE) all its chunks."""

        try:
            with self.db.transaction() as conn:
                cursor = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        except sqlite3.Error as exc:
            raise _storage_error("delete", exc) from exc
        return cursor.rowcount > 0

    def document_stats(self) -> dict[str, Any]:
        """Return status counts plus total chunk and byte counts."""

        try:
            conn = self.db.connection
            rows = conn.execute(
                "SELECT status, COUNT(*) AS n FROM documents GROUP BY status"
            ).fetchall()
            totals = conn.execute(
                """
                SELECT COALESCE(SUM(chunk_count), 0) AS chunks,
                       COALESCE(SUM(size_bytes), 0) AS bytes
                FROM documents
                """
            ).fetchone()
        except sqlite3.Error as exc:
            raise _storage_error("read", exc) from exc
        by_status = {name: 0 for name in _DOCUMENT_STATUSES}
        for row in rows:
            by_status[str(row["status"])] = int(row["n"])
        return {
            "documents": sum(by_status.values()),
            "total_documents": sum(by_status.values()),
            "by_status": by_status,
            "total_chunks": int(totals["chunks"]),
            "total_bytes": int(totals["bytes"]),
        }

    # --- chunks -----------------------------------------------------------
    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Insert chunks in one transaction (no-op for an empty list)."""

        if not chunks:
            return
        rows = [
            (
                chunk.chunk_id,
                chunk.doc_id,
                chunk.chunk_index,
                chunk.page,
                chunk.section,
                chunk.text,
                chunk.token_count,
                _dumps(chunk.metadata),
            )
            for chunk in chunks
        ]
        try:
            with self.db.transaction() as conn:
                conn.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, chunk_index, page, section, text,
                        token_count, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
        except sqlite3.Error as exc:
            raise _storage_error("insert", exc) from exc

    def get_chunks(self, doc_id: str) -> list[Chunk]:
        """Return all chunks of a document in ``chunk_index`` order."""

        try:
            rows = self.db.connection.execute(
                "SELECT * FROM chunks WHERE doc_id = ? ORDER BY chunk_index ASC",
                (doc_id,),
            ).fetchall()
        except sqlite3.Error as exc:
            raise _storage_error("read", exc) from exc
        return [_row_to_chunk(row) for row in rows]

    def get_chunk(self, chunk_id: str) -> Chunk:
        """Return one chunk or raise ``NotFoundError``."""

        try:
            row = self.db.connection.execute(
                "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
        except sqlite3.Error as exc:
            raise _storage_error("read", exc) from exc
        if row is None:
            raise NotFoundError(
                f"chunk {chunk_id} not found", details={"chunk_id": chunk_id}
            )
        return _row_to_chunk(row)

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[Chunk]:
        """Hydrate ids in the caller's order; unresolvable ids are skipped.

        Duplicated ids are returned once (at their first position), matching the
        fail-closed hydration rule in the retrieval contract.
        """

        unique_ids = list(dict.fromkeys(chunk_ids))
        if not unique_ids:
            return []
        placeholders = ", ".join("?" for _ in unique_ids)
        try:
            rows = self.db.connection.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
                unique_ids,
            ).fetchall()
        except sqlite3.Error as exc:
            raise _storage_error("read", exc) from exc
        by_id = {row["chunk_id"]: _row_to_chunk(row) for row in rows}
        return [by_id[cid] for cid in unique_ids if cid in by_id]

    def count_chunks(self) -> int:
        """Return the total number of stored chunks."""

        try:
            row = self.db.connection.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
        except sqlite3.Error as exc:
            raise _storage_error("read", exc) from exc
        return int(row["n"])

    # --- query traces -----------------------------------------------------
    def save_trace(
        self,
        payload: BaseModel | Mapping[str, Any],
        *,
        graph_trace: Mapping[str, Any] | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> str:
        """Persist a query response (or answer payload) and return its trace id.

        ``payload`` may be a ``QueryResponse``, an ``AnswerPayload`` or any mapping
        with the same field names.  Extra diagnostics are stored verbatim in
        ``graph_trace``.
        """

        data = (
            payload.model_dump(mode="json")
            if isinstance(payload, BaseModel)
            else dict(payload)
        )
        graph = dict(graph_trace or {})
        trace_id = str(data.get("trace_id") or new_trace_id())
        validation = data.get("validation") or {}
        retrieved_count = data.get("retrieved_count")
        if retrieved_count is None:
            retrieved = graph.get("retrieved")
            retrieved_count = graph.get("retrieved_count", len(retrieved) if retrieved else 0)
        values = (
            trace_id,
            str(data.get("query", "")),
            data.get("answer", ""),
            int(bool(data.get("abstained", False))),
            float(data.get("confidence", 0.0) or 0.0),
            float(data.get("latency_ms", 0.0) or 0.0),
            provider if provider is not None else graph.get("provider"),
            model if model is not None else graph.get("model"),
            int(retrieved_count or 0),
            _dumps(validation),
            _dumps(graph),
            str(data.get("created_at") or _now()),
        )
        try:
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO query_traces (
                        trace_id, query, answer, abstained, confidence, latency_ms,
                        provider, model, retrieved_count, validation, graph_trace,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    values,
                )
        except sqlite3.Error as exc:
            raise _storage_error("insert", exc) from exc
        return trace_id

    def list_traces(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        """List stored traces, newest first."""

        try:
            rows = self.db.connection.execute(
                """
                SELECT * FROM query_traces
                ORDER BY created_at DESC, trace_id ASC LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        except sqlite3.Error as exc:
            raise _storage_error("read", exc) from exc
        return [_row_to_trace(row) for row in rows]

    def get_trace(self, trace_id: str) -> dict[str, Any]:
        """Return one trace or raise ``NotFoundError``."""

        try:
            row = self.db.connection.execute(
                "SELECT * FROM query_traces WHERE trace_id = ?", (trace_id,)
            ).fetchone()
        except sqlite3.Error as exc:
            raise _storage_error("read", exc) from exc
        if row is None:
            raise NotFoundError(
                f"trace {trace_id} not found", details={"trace_id": trace_id}
            )
        return _row_to_trace(row)

    def trace_stats(self) -> dict[str, Any]:
        """Aggregate latency percentiles, abstention, confidence and providers."""

        try:
            rows = self.db.connection.execute(
                """
                SELECT latency_ms, abstained, confidence, provider
                FROM query_traces
                """
            ).fetchall()
        except sqlite3.Error as exc:
            raise _storage_error("read", exc) from exc
        count = len(rows)
        if count == 0:
            return {
                "count": 0,
                "latency_p50_ms": 0.0,
                "latency_p95_ms": 0.0,
                "abstention_rate": 0.0,
                "avg_confidence": 0.0,
                "by_provider": {},
            }

        def percentile(values: list[float], q: float) -> float:
            # Nearest-rank percentile; deterministic and independent of numpy.
            ordered = sorted(values)
            index = min(count - 1, max(0, math.ceil(q * count) - 1))
            return float(ordered[index])

        latencies = [float(row["latency_ms"] or 0.0) for row in rows]
        providers: dict[str, int] = {}
        for row in rows:
            name = row["provider"] or "unknown"
            providers[str(name)] = providers.get(str(name), 0) + 1
        return {
            "count": count,
            "latency_p50_ms": percentile(latencies, 0.50),
            "latency_p95_ms": percentile(latencies, 0.95),
            "abstention_rate": sum(int(bool(row["abstained"])) for row in rows) / count,
            "avg_confidence": sum(float(row["confidence"] or 0.0) for row in rows) / count,
            "by_provider": providers,
        }

    # --- evaluation -------------------------------------------------------
    def save_eval_run(
        self,
        run_id: str,
        name: str,
        dataset: str | None,
        config: Mapping[str, Any],
        metrics: Mapping[str, Any],
        per_item: list[Mapping[str, Any]],
        *,
        created_at: str | None = None,
        duration_ms: float = 0.0,
    ) -> dict[str, Any]:
        """Persist an evaluation run and return its stored representation."""

        values = (
            run_id,
            name,
            dataset,
            _dumps(dict(config)),
            _dumps(dict(metrics)),
            _dumps(list(per_item)),
            created_at or _now(),
            float(duration_ms),
        )
        try:
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO eval_runs (
                        run_id, name, dataset, config, metrics, per_item,
                        created_at, duration_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    values,
                )
        except sqlite3.Error as exc:
            raise _storage_error("insert", exc) from exc
        return self.get_eval_run(run_id)

    def list_eval_runs(self) -> list[dict[str, Any]]:
        """List all evaluation runs, newest first."""

        try:
            rows = self.db.connection.execute(
                "SELECT * FROM eval_runs ORDER BY created_at DESC, run_id ASC"
            ).fetchall()
        except sqlite3.Error as exc:
            raise _storage_error("read", exc) from exc
        return [_row_to_eval(row) for row in rows]

    def get_eval_run(self, run_id: str) -> dict[str, Any]:
        """Return one eval run or raise ``NotFoundError``."""

        try:
            row = self.db.connection.execute(
                "SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        except sqlite3.Error as exc:
            raise _storage_error("read", exc) from exc
        if row is None:
            raise NotFoundError(
                f"eval run {run_id} not found", details={"run_id": run_id}
            )
        return _row_to_eval(row)

    # --- diagnostics ------------------------------------------------------
    def health(self) -> dict[str, Any]:
        """Return a compact health snapshot (never raises on DB errors)."""

        try:
            conn = self.db.connection
            documents = int(
                conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"]
            )
            chunks = int(conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"])
            return {
                "ok": True,
                "documents": documents,
                "chunks": chunks,
                "schema_version": SCHEMA_VERSION,
            }
        except (sqlite3.Error, NexoraError):
            return {
                "ok": False,
                "documents": 0,
                "chunks": 0,
                "schema_version": SCHEMA_VERSION,
            }
