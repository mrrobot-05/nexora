"""Concurrency regression tests for the single SQLite connection wrapper.

FastAPI serves sync endpoints from a threadpool.  The old ``transaction()``
short-circuited on ``conn.in_transaction``, letting a second thread join and
commit/rollback the first thread's work.  These tests hammer one ``Database``
from eight threads with a start barrier to maximise interleaving.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import pytest

from nexora.models import Chunk, DocumentMeta, QueryResponse, ValidationResult
from nexora.storage.db import init_db
from nexora.storage.repository import Repository

WORKERS = 8
OPERATIONS = 25


def _meta(doc_id: str, sha: str) -> DocumentMeta:
    return DocumentMeta(
        doc_id=doc_id,
        filename="policy.txt",
        sha256=sha,
        mime="text/plain",
        size_bytes=100,
        pages=1,
        chunks=1,
        status="ready",
        created_at=datetime.now(UTC),
    )


def _chunk(doc_id: str, index: int) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}::c0000",
        doc_id=doc_id,
        text="Refunds are allowed within thirty days.",
        chunk_index=index,
        token_count=7,
    )


def _trace(trace_id: str) -> QueryResponse:
    return QueryResponse(
        answer="Refunds are allowed within thirty days.",
        citations=[],
        confidence=0.5,
        abstained=False,
        validation=ValidationResult(passed=True),
        trace_id=trace_id,
    )


def test_eight_threads_interleave_repo_operations_without_losing_writes(tmp_path) -> None:
    """8 threads x 25 operations; row counts must be exact and ids unique."""

    db = init_db(tmp_path / "concurrent.db")
    repo = Repository(db)
    barrier = threading.Barrier(WORKERS)
    errors: list[BaseException] = []

    def worker(worker_id: int) -> None:
        try:
            barrier.wait(timeout=20)
            for index in range(OPERATIONS):
                seq = worker_id * OPERATIONS + index
                doc_id = f"doc-{seq:04d}"
                repo.create_document(_meta(doc_id, f"sha-{seq:04d}"))
                repo.add_chunks([_chunk(doc_id, seq)])
                repo.save_trace(_trace(f"tr-{seq:04d}"))
                # Reads go through the same lock, so they cannot observe a
                # half-committed transaction or fail with "database is locked".
                repo.list_documents(limit=WORKERS * OPERATIONS)
                repo.trace_stats()
        except BaseException as exc:  # pragma: no cover - reported by the assertion
            errors.append(exc)

    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            list(pool.map(worker, range(WORKERS)))

        assert errors == [], f"worker failures: {errors!r}"
        documents = repo.list_documents(limit=WORKERS * OPERATIONS + 10)
        ids = [doc.doc_id for doc in documents]
        assert len(ids) == WORKERS * OPERATIONS
        assert len(set(ids)) == WORKERS * OPERATIONS
        assert repo.count_chunks() == WORKERS * OPERATIONS
        assert repo.trace_stats()["count"] == WORKERS * OPERATIONS
        assert repo.health()["ok"] is True
    finally:
        db.close()


def test_nested_transaction_failure_rolls_back_only_its_own_writes(tmp_path) -> None:
    """Only the outermost transaction commits; an inner failure is isolated."""

    db = init_db(tmp_path / "nested.db")
    sql = """
        INSERT INTO documents (doc_id, filename, sha256, mime, created_at, updated_at)
        VALUES (?, 'policy.txt', ?, 'text/plain', ?, ?)
    """
    now = datetime.now(UTC).isoformat()
    try:
        with db.transaction() as conn:
            conn.execute(sql, ("doc-outer", "sha-outer", now, now))
            with pytest.raises(RuntimeError, match="boom"), db.transaction() as inner:
                inner.execute(sql, ("doc-inner", "sha-inner", now, now))
                raise RuntimeError("boom")
            # The surrounding transaction is still usable after the inner one
            # failed; its write must survive the outer commit.
            assert db._tx_depth == 1

        rows = db._query("SELECT doc_id FROM documents ORDER BY doc_id")
        assert [row["doc_id"] for row in rows] == ["doc-outer"]
        assert db._tx_depth == 0
        assert not db.connection.in_transaction
    finally:
        db.close()


def test_serialized_writes_keep_each_transaction_atomic(tmp_path) -> None:
    """A failing write leaves no partial rows behind under concurrent load."""

    db = init_db(tmp_path / "atomic.db")
    barrier = threading.Barrier(WORKERS)
    committed: list[str] = []
    errors: list[BaseException] = []

    def worker(worker_id: int) -> None:
        try:
            barrier.wait(timeout=20)
            doc_id = f"doc-{worker_id}"
            try:
                with db.transaction() as conn:
                    conn.execute(
                        """
                        INSERT INTO documents
                            (doc_id, filename, sha256, mime, created_at, updated_at)
                        VALUES (?, 'policy.txt', ?, 'text/plain', ?, ?)
                        """,
                        (doc_id, f"sha-{worker_id}", "t", "t"),
                    )
                    if worker_id % 2:
                        raise RuntimeError("deliberate rollback")
            except RuntimeError:
                return
            committed.append(doc_id)
        except BaseException as exc:  # pragma: no cover - reported by the assertion
            errors.append(exc)

    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            list(pool.map(worker, range(WORKERS)))

        assert errors == []
        rows = db._query("SELECT doc_id FROM documents")
        assert sorted(row["doc_id"] for row in rows) == sorted(committed)
        assert len(rows) == WORKERS // 2
    finally:
        db.close()
