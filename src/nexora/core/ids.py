"""Deterministic identifiers and hashing helpers.

Random identifiers use UUID4 only (never UUID1, which leaks host/MAC/time).
Derived identifiers are pure functions so they stay stable across runs and
processes, which is required for chunk provenance and deduplication.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4


def new_doc_id() -> str:
    """Return a fresh, URL-safe document id."""
    return f"doc_{uuid4().hex}"


def new_chunk_id(doc_id: str, index: int) -> str:
    """Return a stable chunk id derived from its document and 0-based index."""
    return f"{doc_id}_c{index:06d}"


def new_trace_id() -> str:
    """Return a fresh, URL-safe trace id for a query lifecycle."""
    return f"tr_{uuid4().hex}"


def new_request_id() -> str:
    """Return a fresh, URL-safe request correlation id."""
    return uuid4().hex


def sha256_bytes(data: bytes) -> str:
    """Return the hex SHA-256 digest of a byte string."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Stream a file through SHA-256 and return its hex digest."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(text: str) -> str:
    """Return a short, deterministic, URL-safe hash of a string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
