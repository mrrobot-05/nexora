"""SQLite connection management and schema migrations.

Only the standard library :mod:`sqlite3` is used.  All writes go through
parameterized statements (see :mod:`nexora.storage.repository`); this module owns
DDL, foreign key / WAL setup, the optional FTS5 index and the ``Database``
connection wrapper.

Thread-safety trade-off
-----------------------
A single connection is shared by every caller (FastAPI runs sync endpoints in a
threadpool).  One re-entrant lock serialises *every* use of that connection -
reads, writes, DDL and commit/rollback - so two endpoints can never join, commit
or roll back each other's work.  This is a deliberate choice of single-writer
serialisation over connection-per-thread for simplicity: SQLite writes are
serial by nature anyway, and WAL still allows external readers to query the
database file concurrently.  Nested :meth:`Database.transaction` calls use
per-thread depth plus SAVEPOINTs, so only the outermost transaction commits and
an inner failure rolls back only the inner work.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from nexora.core.errors import NexoraError

SCHEMA_VERSION = 1

# Every statement must be idempotent: init_db() may be called on every startup.
MIGRATIONS: list[str] = [
    """
    CREATE TABLE IF NOT EXISTS documents (
        doc_id       TEXT PRIMARY KEY,
        filename     TEXT NOT NULL,
        sha256       TEXT NOT NULL UNIQUE,
        mime         TEXT NOT NULL,
        size_bytes   INTEGER NOT NULL DEFAULT 0,
        pages        INTEGER NOT NULL DEFAULT 0,
        chunk_count  INTEGER NOT NULL DEFAULT 0,
        status       TEXT NOT NULL DEFAULT 'pending',
        error        TEXT,
        tags         TEXT NOT NULL DEFAULT '[]',
        created_at   TEXT NOT NULL,
        updated_at   TEXT NOT NULL,
        indexed_at   TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chunks (
        chunk_id     TEXT PRIMARY KEY,
        doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
        chunk_index  INTEGER NOT NULL,
        page         INTEGER,
        section      TEXT,
        text         TEXT NOT NULL,
        token_count  INTEGER NOT NULL DEFAULT 0,
        metadata     TEXT NOT NULL DEFAULT '{}',
        UNIQUE(doc_id, chunk_index)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS query_traces (
        trace_id        TEXT PRIMARY KEY,
        query           TEXT NOT NULL,
        answer          TEXT,
        abstained       INTEGER NOT NULL DEFAULT 0,
        confidence      REAL NOT NULL DEFAULT 0,
        latency_ms      REAL NOT NULL DEFAULT 0,
        provider        TEXT,
        model           TEXT,
        retrieved_count INTEGER NOT NULL DEFAULT 0,
        validation      TEXT NOT NULL DEFAULT '{}',
        graph_trace     TEXT NOT NULL DEFAULT '{}',
        created_at      TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS eval_runs (
        run_id      TEXT PRIMARY KEY,
        name        TEXT NOT NULL,
        dataset     TEXT,
        config      TEXT NOT NULL DEFAULT '{}',
        metrics     TEXT NOT NULL DEFAULT '{}',
        per_item    TEXT NOT NULL DEFAULT '[]',
        created_at  TEXT NOT NULL,
        duration_ms REAL NOT NULL DEFAULT 0
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status)",
    "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)",
    "CREATE INDEX IF NOT EXISTS idx_query_traces_created_at ON query_traces(created_at)",
]

_FTS_DDL: tuple[str, ...] = (
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        chunk_id UNINDEXED,
        doc_id UNINDEXED,
        text,
        tokenize='unicode61'
    )
    """,
    """
    CREATE TRIGGER IF NOT EXISTS chunks_fts_ai AFTER INSERT ON chunks BEGIN
        INSERT INTO chunks_fts(chunk_id, doc_id, text)
        VALUES (new.chunk_id, new.doc_id, new.text);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS chunks_fts_ad AFTER DELETE ON chunks BEGIN
        DELETE FROM chunks_fts WHERE chunk_id = old.chunk_id;
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS chunks_fts_au AFTER UPDATE ON chunks BEGIN
        DELETE FROM chunks_fts WHERE chunk_id = old.chunk_id;
        INSERT INTO chunks_fts(chunk_id, doc_id, text)
        VALUES (new.chunk_id, new.doc_id, new.text);
    END
    """,
)


def connect(path: Path) -> sqlite3.Connection:
    """Open a configured connection; the caller owns and must close it."""

    target = Path(path)
    conn = sqlite3.connect(
        str(target),
        timeout=5.0,
        check_same_thread=False,
        isolation_level=None,  # explicit transactions via Database.transaction()
    )
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
    except sqlite3.Error as exc:
        conn.close()
        raise NexoraError(
            "failed to configure the SQLite connection",
            code="storage_error",
            details={"error": str(exc)},
        ) from exc
    return conn


def _create_fts(conn: sqlite3.Connection) -> bool:
    """Create the FTS5 index and sync triggers; return False if unavailable."""

    try:
        for statement in _FTS_DDL:
            conn.execute(statement)
    except sqlite3.OperationalError:
        # FTS5 is an optional SQLite compile-time module.  The rest of the
        # schema and all repository operations must still work without it.
        return False
    return True


class Database:
    """A small, explicit connection wrapper with serialized transaction support.

    All connection access goes through the re-entrant lock owned here (see the
    module docstring).  Prefer :meth:`_execute`, :meth:`_executemany`,
    :meth:`_query`, :meth:`_query_one` and :meth:`transaction` over touching the
    raw connection, so reads cannot interleave with another thread's writes.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._conn: sqlite3.Connection | None = None
        self.fts_enabled = False
        self._lock = threading.RLock()
        self._local = threading.local()
        self._initialize()

    @property
    def connection(self) -> sqlite3.Connection:
        """Return the live connection (opening it lazily if needed)."""

        with self._lock:
            if self._conn is None:
                self._conn = connect(self.path)
            return self._conn

    # Readable alias used by repository code and tests.
    conn = connection

    @property
    def _tx_depth(self) -> int:
        """Nesting depth of transactions opened by the current thread."""

        return int(getattr(self._local, "depth", 0))

    # -- guarded connection helpers ---------------------------------------

    def _execute(self, sql: str, params: Any = ()) -> sqlite3.Cursor:
        """Execute one statement under the lock and return its cursor."""

        with self._lock:
            return self.connection.execute(sql, params)

    def _executemany(self, sql: str, seq_of_params: Any) -> sqlite3.Cursor:
        """Execute a batched statement under the lock and return its cursor."""

        with self._lock:
            return self.connection.executemany(sql, seq_of_params)

    def _query(self, sql: str, params: Any = ()) -> list[sqlite3.Row]:
        """Run a read under the lock and materialize all matching rows."""

        with self._lock:
            return self.connection.execute(sql, params).fetchall()

    def _query_one(self, sql: str, params: Any = ()) -> sqlite3.Row | None:
        """Run a read under the lock and materialize a single row."""

        with self._lock:
            return self.connection.execute(sql, params).fetchone()

    def _initialize(self) -> None:
        with self._lock:
            conn = self.connection
            try:
                for statement in MIGRATIONS:
                    conn.execute(statement)
                self.fts_enabled = _create_fts(conn)
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            except sqlite3.Error as exc:
                raise NexoraError(
                    "failed to initialize the SQLite database",
                    code="storage_error",
                    details={"error": str(exc)},
                ) from exc

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield the connection inside a transaction; rollback on any error.

        The lock is held for the whole body, so no other thread can observe or
        join an in-flight transaction.  Nesting is tracked per thread: the
        outermost call opens ``BEGIN IMMEDIATE`` and owns commit/rollback;
        nested calls use a SAVEPOINT so their failure rolls back only their own
        writes and leaves the surrounding transaction intact.
        """

        with self._lock:
            conn = self.connection
            depth = self._tx_depth
            if depth == 0:
                conn.execute("BEGIN IMMEDIATE")
            else:
                savepoint = f"nexora_sp_{depth}"
                conn.execute(f"SAVEPOINT {savepoint}")
            self._local.depth = depth + 1
            try:
                yield conn
            except BaseException:
                if depth == 0:
                    conn.rollback()
                else:
                    conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                    conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                raise
            else:
                if depth == 0:
                    conn.commit()
                else:
                    conn.execute(f"RELEASE SAVEPOINT {savepoint}")
            finally:
                self._local.depth = depth

    def close(self) -> None:
        """Close the connection; subsequent calls transparently reopen it."""

        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> Database:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def init_db(path: Path | str) -> Database:
    """Create parent directories, apply migrations and return a wrapped DB."""

    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return Database(db_path)
