"""Chroma-backed dense vector store.

Chroma 1.5.9 notes (verified against the installed package):

* ``PersistentClient(path=..., settings=ChromaSettings(anonymized_telemetry=False))``
  is the local persistence API; ``get_or_create_collection(name, metadata=...)``
  still accepts ``{"hnsw:space": "cosine"}`` and arbitrary string metadata.
* ``Collection.upsert(ids, embeddings, documents, metadatas)`` and
  ``Collection.query(query_embeddings, n_results, where, include)`` are used.
  Both ``{"doc_id": {"$eq": ...}}`` and ``{"doc_id": {"$in": [...]}}`` filters
  are supported by this version.
* Cosine distance is returned directly in ``distances``; similarity is
  ``1 - distance``.

A collection records the :func:`embedding_fingerprint` of the embedder used to
build it. Querying a collection built with a different model/dimension raises
rather than returning meaningless neighbours.
"""

from __future__ import annotations

import logging
import threading
from contextlib import suppress
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from nexora.config import Settings
from nexora.core.errors import NexoraError
from nexora.models import Chunk

from .embeddings import Embedder, embedding_fingerprint

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """Persistent Chroma collection with an embedded-provenance filter."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        *,
        reset_on_fingerprint_mismatch: bool = False,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.fingerprint = embedding_fingerprint(embedder)
        self._reset_on_mismatch = reset_on_fingerprint_mismatch
        self._lock = threading.RLock()
        index_path: Path = settings.index_dir / "chroma"
        index_path.mkdir(parents=True, exist_ok=True)
        self.path = index_path
        self._client = chromadb.PersistentClient(
            path=str(index_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._create_collection()
        self._verify_fingerprint()

    def _metadata(self) -> dict[str, str]:
        return {
            "hnsw:space": "cosine",
            "embedding_fingerprint": self.fingerprint,
        }

    def _create_collection(self):  # noqa: ANN202 - Chroma Collection type
        return self._client.get_or_create_collection(
            name=self.settings.collection_name,
            metadata=self._metadata(),
        )

    def _verify_fingerprint(self) -> None:
        stored = (self._collection.metadata or {}).get("embedding_fingerprint")
        if stored == self.fingerprint:
            return
        detail = {
            "collection": self.settings.collection_name,
            "stored_fingerprint": stored,
            "current_fingerprint": self.fingerprint,
            "embedder": self.embedder.name,
        }
        if self._reset_on_mismatch:
            logger.warning(
                "chroma collection fingerprint mismatch; dropping and rebuilding it",
                extra=detail,
            )
            self.reset()
            return
        # Never leak SQLite handles when refusing a collection. chromadb's factory is
        # typed as ClientAPI, but the runtime PersistentClient (Client) implements close().
        self._client.close()  # type: ignore[attr-defined]  # audited third-party stub
        raise NexoraError(
            "Chroma collection was built with a different embedding model or "
            "dimension; reindex the documents before querying (see ensure_consistent/reindex_all)",
            code="index_fingerprint_mismatch",
            details=detail,
        )

    def _ensure_collection(self):  # noqa: ANN202 - Chroma Collection type
        """Return a live collection, recreating it if Chroma lost it."""
        try:
            self._client.get_collection(name=self.settings.collection_name)
        except Exception:
            logger.warning(
                "chroma collection %s is missing; recreating it",
                self.settings.collection_name,
            )
            self._collection = self._create_collection()
        return self._collection

    @staticmethod
    def _metadata_for_chunk(chunk: Chunk) -> dict[str, str | int]:
        """Chroma metadata must be scalar.

        ``page=None`` becomes ``-1`` and ``section=None`` becomes ``""``
        because paged and flat documents differ in provenance granularity.
        """
        return {
            "doc_id": chunk.doc_id,
            "chunk_index": int(chunk.chunk_index),
            "page": int(chunk.page) if chunk.page is not None else -1,
            "section": chunk.section or "",
            "token_count": int(chunk.token_count),
        }

    def upsert(self, chunks: list[Chunk]) -> int:
        """Embed and upsert chunks, returning the number written."""
        if not chunks:
            return 0
        embeddings: list[list[float]] = []
        batch_size = max(1, int(self.settings.embedding_batch_size))
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = self.embedder.embed_documents([chunk.text for chunk in batch])
            if len(vectors) != len(batch):
                raise NexoraError(
                    "embedder returned a different number of vectors than inputs",
                    code="embedding_failed",
                )
            for vector in vectors:
                if len(vector) != self.embedder.dimension:
                    raise NexoraError(
                        f"embedding dimension {len(vector)} does not match "
                        f"{self.embedder.dimension}; refusing to corrupt the collection",
                        code="embedding_dimension_mismatch",
                        details={"actual": len(vector), "expected": self.embedder.dimension},
                    )
            embeddings.extend(vectors)
        with self._lock:
            collection = self._ensure_collection()
            collection.upsert(
                ids=[chunk.chunk_id for chunk in chunks],
                embeddings=embeddings,
                documents=[chunk.text for chunk in chunks],
                metadatas=[self._metadata_for_chunk(chunk) for chunk in chunks],
            )
        return len(chunks)

    def query(
        self,
        text: str,
        *,
        top_k: int,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[str, float, str]]:
        """Return ``(chunk_id, cosine_similarity, text)`` ordered best-first."""
        if top_k <= 0 or doc_ids == []:
            return []
        vector = self.embedder.embed_query(text)
        if len(vector) != self.embedder.dimension:
            raise NexoraError(
                f"query embedding dimension {len(vector)} does not match {self.embedder.dimension}",
                code="embedding_dimension_mismatch",
                details={"actual": len(vector), "expected": self.embedder.dimension},
            )
        if not any(value != 0.0 for value in vector):
            # Empty/whitespace-free query text has no dense representation.
            return []
        where: dict[str, object] | None = None
        if doc_ids is not None:
            where = (
                {"doc_id": {"$eq": doc_ids[0]}}
                if len(doc_ids) == 1
                else {"doc_id": {"$in": list(doc_ids)}}
            )
        with self._lock:
            collection = self._ensure_collection()
            try:
                if collection.count() == 0:
                    return []
                result = collection.query(
                    query_embeddings=[vector],
                    n_results=max(1, int(top_k)),
                    where=where,
                    include=["documents", "distances"],
                )
            except Exception as exc:
                # "Collection does not exist" is a recoverable startup race.
                if "does not exist" not in str(exc):
                    raise
                logger.warning("chroma query raced with collection recreation: %s", exc)
                self._collection = self._create_collection()
                if self._collection.count() == 0:
                    return []
                result = self._collection.query(
                    query_embeddings=[vector],
                    n_results=max(1, int(top_k)),
                    where=where,
                    include=["documents", "distances"],
                )
        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        return [
            (str(chunk_id), float(1.0 - distance), str(document))
            for chunk_id, distance, document in zip(ids, distances, documents, strict=False)
        ]

    def delete_document(self, doc_id: str) -> None:
        """Delete every vector belonging to ``doc_id`` (no-op if absent)."""
        with self._lock:
            collection = self._ensure_collection()
            collection.delete(where={"doc_id": {"$eq": doc_id}})

    def delete_chunks(self, ids: list[str]) -> None:
        """Delete specific chunk ids (no-op for an empty list)."""
        if not ids:
            return
        with self._lock:
            collection = self._ensure_collection()
            collection.delete(ids=list(ids))

    def count(self) -> int:
        with self._lock:
            try:
                return int(self._collection.count())
            except Exception:
                return 0

    def reset(self) -> None:
        """Delete and recreate the collection (used by reindex/recovery)."""
        with self._lock:
            with suppress(Exception):  # collection may already be gone
                self._client.delete_collection(name=self.settings.collection_name)
            self._collection = self._create_collection()

    def health(self) -> dict[str, object]:
        try:
            count = self.count()
            return {
                "ok": True,
                "collection": self.settings.collection_name,
                "count": count,
                "fingerprint": self.fingerprint,
                "embedder": self.embedder.name,
                "path": str(self.path),
            }
        except Exception as exc:  # pragma: no cover - defensive health probe
            return {"ok": False, "error": str(exc)}

    def close(self) -> None:
        """Release the Chroma SQLite handles (useful in tests on Windows)."""
        with self._lock:
            # chromadb's ClientAPI stub omits close(); the runtime Client has it.
            self._client.close()  # type: ignore[attr-defined]  # audited third-party stub
