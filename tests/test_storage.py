"""Tests for SQLite schema, repository CRUD, cascade deletes and analytics."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest

from nexora.core.errors import NexoraError, NotFoundError
from nexora.models import Chunk, DocumentMeta, QueryResponse, ValidationResult
from nexora.storage import db as db_module
from nexora.storage.db import SCHEMA_VERSION, init_db
from nexora.storage.repository import Repository


def _meta(doc_id: str = "doc-1", sha: str = "sha-1", **overrides: object) -> DocumentMeta:
    values: dict[str, object] = {
        "doc_id": doc_id,
        "filename": "policy.txt",
        "sha256": sha,
        "mime": "text/plain",
        "size_bytes": 1234,
        "pages": 2,
        "chunks": 0,
        "status": "processing",
        "created_at": datetime.now(UTC),
        "tags": ["policy"],
    }
    values.update(overrides)
    return DocumentMeta.model_validate(values)


def _chunk(doc_id: str = "doc-1", index: int = 0, text: str = "Refunds in 30 days") -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}::c{index:04d}",
        doc_id=doc_id,
        text=text,
        page=index + 1,
        section="Returns",
        chunk_index=index,
        token_count=4,
        metadata={"source": "unit-test"},
    )


def test_schema_pragmas_and_health(repo: Repository) -> None:
    conn = repo.db.connection
    assert conn.row_factory is sqlite3.Row
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert repo.db.fts_enabled is True
    assert repo.health() == {
        "ok": True,
        "documents": 0,
        "chunks": 0,
        "schema_version": 1,
    }


def test_document_crud_and_stats(repo: Repository) -> None:
    meta = repo.create_document(_meta())
    assert repo.get_document("doc-1") == meta
    assert repo.get_document_by_sha("sha-1") == meta
    assert repo.get_document_by_sha("missing") is None
    assert [item.doc_id for item in repo.list_documents(status="processing")] == ["doc-1"]
    assert repo.list_documents(status="ready") == []

    with pytest.raises(NotFoundError):
        repo.get_document("nope")
    with pytest.raises(NexoraError):
        repo.create_document(_meta(doc_id="other", sha="sha-1"))

    ready = repo.update_document_status(
        "doc-1", "ready", pages=3, chunk_count=2
    )
    assert ready.status == "ready"
    assert ready.pages == 3
    assert ready.chunks == 2
    stats = repo.document_stats()
    assert stats["by_status"]["ready"] == 1
    assert stats["total_chunks"] == 2
    assert stats["total_bytes"] == 1234

    assert repo.delete_document("doc-1") is True
    assert repo.delete_document("doc-1") is False
    with pytest.raises(NotFoundError):
        repo.get_document("doc-1")


def test_chunk_crud_cascade_and_order_preserving_hydration(repo: Repository) -> None:
    repo.create_document(_meta())
    repo.add_chunks([_chunk(index=2), _chunk(index=0), _chunk(index=1)])
    assert repo.count_chunks() == 3
    assert [chunk.chunk_index for chunk in repo.get_chunks("doc-1")] == [0, 1, 2]
    assert repo.get_chunk("doc-1::c0001").token_count == 4
    hydrated = repo.get_chunks_by_ids(
        ["doc-1::c0002", "missing", "doc-1::c0000", "doc-1::c0002"]
    )
    assert [chunk.chunk_id for chunk in hydrated] == [
        "doc-1::c0002",
        "doc-1::c0000",
    ]
    with pytest.raises(NotFoundError):
        repo.get_chunk("missing")
    repo.delete_document("doc-1")
    assert repo.count_chunks() == 0


def test_fts_index_stays_in_sync(repo: Repository) -> None:
    repo.create_document(_meta())
    repo.add_chunks([_chunk(text="Warranty coverage lasts twelve months")])
    conn = repo.db.connection
    rows = conn.execute(
        "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ?", ("Warranty",)
    ).fetchall()
    assert [row["chunk_id"] for row in rows] == ["doc-1::c0000"]
    repo.delete_document("doc-1")
    assert conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == 0


def test_fts5_fallback_degrades_gracefully(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        db_module,
        "_FTS_DDL",
        ("CREATE VIRTUAL TABLE chunks_fts USING missing_fts_module(x)",),
    )
    db = init_db(tmp_path / "no-fts" / "nexora.db")
    try:
        fallback_repo = Repository(db)
        assert db.fts_enabled is False
        fallback_repo.create_document(_meta())
        fallback_repo.add_chunks([_chunk()])
        assert fallback_repo.count_chunks() == 1
        assert fallback_repo.health()["ok"] is True
    finally:
        db.close()


def test_transaction_rolls_back_on_error(repo: Repository) -> None:
    repo.create_document(_meta())
    with pytest.raises(RuntimeError, match="boom"), repo.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO chunks (chunk_id, doc_id, chunk_index, text)
            VALUES (?, ?, ?, ?)
            """,
            ("doc-1::c0000", "doc-1", 0, "temporary"),
        )
        raise RuntimeError("boom")
    assert repo.count_chunks() == 0


def _trace(trace_id: str, latency: float, abstained: bool, provider: str) -> QueryResponse:
    return QueryResponse(
        answer="Refunds are allowed within 30 days.",
        citations=[],
        confidence=0.8,
        abstained=abstained,
        validation=ValidationResult(passed=True),
        trace_id=trace_id,
        latency_ms=latency,
    )


def test_trace_crud_and_statistics(repo: Repository) -> None:
    repo.save_trace(
        _trace("tr-1", 10.0, False, "gemini"),
        graph_trace={"retrieved": [1, 2], "provider": "gemini"},
    )
    repo.save_trace(
        _trace("tr-2", 20.0, True, "mock"), graph_trace={"provider": "mock"}
    )
    repo.save_trace(
        _trace("tr-3", 100.0, False, "mock"), graph_trace={"provider": "mock"}
    )

    trace = repo.get_trace("tr-1")
    assert trace["provider"] == "gemini"
    assert trace["retrieved_count"] == 2
    assert trace["validation"]["passed"] is True
    assert len(repo.list_traces(limit=2)) == 2
    with pytest.raises(NotFoundError):
        repo.get_trace("missing")

    stats = repo.trace_stats()
    assert stats["count"] == 3
    assert stats["latency_p50_ms"] == 20.0
    assert stats["latency_p95_ms"] == 100.0
    assert stats["abstention_rate"] == pytest.approx(1 / 3)
    assert stats["avg_confidence"] == pytest.approx(0.8)
    assert stats["by_provider"] == {"gemini": 1, "mock": 2}


def test_eval_run_crud(repo: Repository) -> None:
    saved = repo.save_eval_run(
        "run-1", "baseline", "golden.jsonl", {"k": 6}, {"recall@6": 0.9},
        [{"id": "q1", "ok": True}], duration_ms=120.0,
    )
    assert saved["name"] == "baseline"
    assert saved["metrics"] == {"recall@6": 0.9}
    assert repo.get_eval_run("run-1")["per_item"] == [{"id": "q1", "ok": True}]
    assert [item["run_id"] for item in repo.list_eval_runs()] == ["run-1"]
    with pytest.raises(NotFoundError):
        repo.get_eval_run("missing")
