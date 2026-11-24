"""Index lifecycle service and the one-call stack factory.

SQLite is the source of truth: both indexes can always be rebuilt from it.
``build_index_stack`` (defined here, the single wiring entry point) creates the
embedder, both indexes, the :class:`NexoraIndexer` and the
:class:`~nexora.retrieval.hybrid.HybridRetriever` and runs startup consistency
checks.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from nexora.config import Settings
from nexora.core.errors import NexoraError
from nexora.models import Chunk
from nexora.storage.repository import Repository

from .bm25 import BM25Index
from .embeddings import embedding_fingerprint, get_embedder
from .vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from nexora.retrieval.hybrid import HybridRetriever


class NexoraIndexer:
    """Keep Chroma and BM25 in sync with ingested chunks in SQLite."""

    def __init__(
        self,
        repo: Repository,
        vector_store: ChromaVectorStore,
        bm25: BM25Index,
        settings: Settings,
    ) -> None:
        self.repo = repo
        self.vector_store = vector_store
        self.bm25 = bm25
        self.settings = settings

    def _chunks_from_sqlite(self) -> tuple[list[Chunk], int]:
        """Load every stored chunk (SQLite is the recovery source of truth)."""
        documents = self.repo.list_documents(limit=1_000_000)
        chunks: list[Chunk] = []
        for document in documents:
            chunks.extend(self.repo.get_chunks(document.doc_id))
        return chunks, len(documents)

    def index_document(self, doc_id: str, chunks: list[Chunk]) -> None:
        """Replace all index entries for a document (ingestion protocol)."""
        self.vector_store.delete_document(doc_id)
        self.bm25.remove_document(doc_id)
        if chunks:
            self.vector_store.upsert(chunks)
            self.bm25.add(chunks)
        if not self.bm25.save():
            logger.warning("BM25 index could not be persisted for %s", doc_id)

    def remove_document(self, doc_id: str) -> None:
        """Remove all index entries for a document (ingestion protocol)."""
        self.vector_store.delete_document(doc_id)
        self.bm25.remove_document(doc_id)
        if not self.bm25.save():
            logger.warning("BM25 index could not be persisted for %s", doc_id)

    def reindex_all(self) -> dict[str, object]:
        """Drop both indexes and rebuild them entirely from SQLite."""
        chunks, documents = self._chunks_from_sqlite()
        self.vector_store.reset()
        self.bm25.build(chunks)
        if chunks:
            self.vector_store.upsert(chunks)
        self.bm25.save()
        report: dict[str, object] = {
            "documents": documents,
            "chunks": len(chunks),
            "chroma_chunks": self.vector_store.count(),
            "bm25_chunks": self.bm25.count(),
            "fingerprint": self.vector_store.fingerprint,
        }
        logger.info("reindexed all documents from SQLite", extra=report)
        return report

    def ensure_consistent(self) -> dict[str, object]:
        """Rebuild whichever index is missing or behind SQLite.

        Called at application startup. Fingerprint mismatches are handled by
        :func:`build_index_stack` before this method runs, but a direct caller
        with a stale collection still gets a full Chroma rebuild here.
        """
        sqlite_count = self.repo.count_chunks()
        chroma_before = self.vector_store.count()
        bm25_before = self.bm25.count()
        chroma_missing = chroma_before != sqlite_count
        bm25_missing = bm25_before != sqlite_count or (
            sqlite_count > 0 and not self.bm25.path.exists()
        )
        report: dict[str, object] = {
            "sqlite_chunks": sqlite_count,
            "chroma_chunks_before": chroma_before,
            "bm25_chunks_before": bm25_before,
            "chroma_rebuilt": False,
            "bm25_rebuilt": False,
        }
        if not chroma_missing and not bm25_missing:
            report.update(
                {
                    "chroma_chunks_after": chroma_before,
                    "bm25_chunks_after": bm25_before,
                    "consistent": True,
                }
            )
            return report

        logger.warning(
            "index drift detected; rebuilding from SQLite",
            extra={
                "sqlite_chunks": sqlite_count,
                "chroma_chunks": chroma_before,
                "bm25_chunks": bm25_before,
            },
        )
        chunks, _ = self._chunks_from_sqlite()
        if chroma_missing:
            self.vector_store.reset()
            if chunks:
                self.vector_store.upsert(chunks)
            report["chroma_rebuilt"] = True
        if bm25_missing:
            self.bm25.build(chunks)
            self.bm25.save()
            report["bm25_rebuilt"] = True
        report.update(
            {
                "chroma_chunks_after": self.vector_store.count(),
                "bm25_chunks_after": self.bm25.count(),
                "consistent": (
                    self.vector_store.count() == sqlite_count
                    and self.bm25.count() == sqlite_count
                ),
            }
        )
        return report

    def stats(self) -> dict[str, object]:
        """Compact counts and embedding identity for /system diagnostics."""
        return {
            "sqlite_chunks": self.repo.count_chunks(),
            "chroma_chunks": self.vector_store.count(),
            "bm25_chunks": self.bm25.count(),
            "embedder": self.vector_store.embedder.name,
            "dimension": self.vector_store.embedder.dimension,
            "fingerprint": embedding_fingerprint(self.vector_store.embedder),
        }


def build_index_stack(
    settings: Settings, repo: Repository
) -> tuple[NexoraIndexer, HybridRetriever]:
    """Create and wire the full indexing/retrieval stack.

    The only stack factory in the codebase. If the persisted Chroma collection
    was built with a different embedding fingerprint, it is dropped and
    re-embedded from SQLite instead of failing startup.
    """
    # Imported here to keep the indexing layer independent at module import time.
    from nexora.retrieval.hybrid import HybridRetriever

    embedder = get_embedder(settings)
    try:
        vector_store = ChromaVectorStore(settings, embedder)
    except NexoraError as exc:
        if exc.code != "index_fingerprint_mismatch":
            raise
        logger.warning(
            "discarding incompatible Chroma collection; it will be rebuilt from SQLite",
            extra=exc.details,
        )
        vector_store = ChromaVectorStore(
            settings, embedder, reset_on_fingerprint_mismatch=True
        )

    bm25 = BM25Index(settings)
    bm25.load()  # missing/corrupt/stale files simply trigger a rebuild below
    indexer = NexoraIndexer(repo, vector_store, bm25, settings)
    indexer.ensure_consistent()
    retriever = HybridRetriever(vector_store, bm25, repo, embedder, settings)
    return indexer, retriever


__all__ = ["NexoraIndexer", "build_index_stack"]
