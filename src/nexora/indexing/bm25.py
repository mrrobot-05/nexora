"""BM25 sparse index with deterministic tokenisation and pickle persistence.

Tokenisation is deliberately simple: lowercase ``[a-z0-9]+`` pieces with a
small English stopword list and **no stemming**. Stemmers add a dependency and
make persisted token corpora sensitive to library version changes; a stable,
auditable tokenizer matters more at portfolio scale, and BM25 already benefits
from exact lexical matches. The tokenizer version is fingerprinted into the
pickle so a changing tokenisation scheme triggers a rebuild instead of silently
querying a mismatched corpus.

``BM25Okapi`` is corpus-global: every ``add``/``remove_document`` rebuilds its
IDF statistics from scratch. That is O(n) per mutation but cheap for the few
thousand chunks targeted by v1, and it keeps scores correct.
"""

from __future__ import annotations

import hashlib
import logging
import pickle
import re
import threading
from pathlib import Path

from rank_bm25 import BM25Okapi

from nexora.config import Settings
from nexora.models import Chunk

logger = logging.getLogger(__name__)

INDEX_VERSION = 1
TOKENIZER_VERSION = "bm25-tokenizer-v1"
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "you",
        "your",
    }
)
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenizer_fingerprint() -> str:
    """Fingerprint tokenisation rules so persisted corpora self-invalidate."""
    payload = "|".join((TOKENIZER_VERSION, _TOKEN_PATTERN.pattern, ",".join(sorted(STOPWORDS))))
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()[:12]


def tokenize(text: str) -> list[str]:
    """Lowercase word pieces without stemming, minus common English stopwords."""
    return [token for token in _TOKEN_PATTERN.findall(text.lower()) if token not in STOPWORDS]


class BM25Index:
    """In-memory BM25 corpus with on-disk persistence."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.path: Path = settings.index_dir / "bm25.pkl"
        self.chunk_ids: list[str] = []
        self.doc_ids: list[str] = []
        self.texts: list[str] = []
        self._tokens: list[list[str]] = []
        self.bm25: BM25Okapi | None = None
        self._lock = threading.RLock()

    def _rebuild(self) -> None:
        """Rebuild corpus-global IDF statistics (caller holds the lock)."""
        if not self._tokens or not any(self._tokens):
            self.bm25 = None
            return
        self.bm25 = BM25Okapi(self._tokens)

    def build(self, chunks: list[Chunk]) -> None:
        """Replace the whole corpus with ``chunks``."""
        with self._lock:
            self.chunk_ids = [chunk.chunk_id for chunk in chunks]
            self.doc_ids = [chunk.doc_id for chunk in chunks]
            self.texts = [chunk.text for chunk in chunks]
            self._tokens = [tokenize(chunk.text) for chunk in chunks]
            self._rebuild()

    def add(self, chunks: list[Chunk]) -> None:
        """Append chunks and rebuild BM25 over the full corpus."""
        if not chunks:
            return
        with self._lock:
            self.chunk_ids.extend(chunk.chunk_id for chunk in chunks)
            self.doc_ids.extend(chunk.doc_id for chunk in chunks)
            self.texts.extend(chunk.text for chunk in chunks)
            self._tokens.extend(tokenize(chunk.text) for chunk in chunks)
            self._rebuild()

    def remove_document(self, doc_id: str) -> None:
        """Drop all chunks of ``doc_id`` and rebuild."""
        with self._lock:
            keep = [index for index, owner in enumerate(self.doc_ids) if owner != doc_id]
            if len(keep) == len(self.doc_ids):
                return
            self.chunk_ids = [self.chunk_ids[i] for i in keep]
            self.doc_ids = [self.doc_ids[i] for i in keep]
            self.texts = [self.texts[i] for i in keep]
            self._tokens = [self._tokens[i] for i in keep]
            self._rebuild()

    def save(self, path: Path | None = None) -> bool:
        """Persist corpus text (not the BM25 object) with versioned pickle.

        Returns ``False`` on any failure; callers can simply rebuild instead.
        """
        target = Path(path) if path is not None else self.path
        payload = {
            "version": INDEX_VERSION,
            "tokenizer_version": tokenizer_fingerprint(),
            "chunk_ids": self.chunk_ids,
            "doc_ids": self.doc_ids,
            "texts": self.texts,
        }
        with self._lock:
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(target.suffix + ".tmp")
                with tmp.open("wb") as handle:
                    pickle.dump(payload, handle, protocol=4)  # explicit protocol
                tmp.replace(target)
                return True
            except Exception as exc:
                logger.warning("could not persist BM25 index to %s: %s", target, exc)
                return False

    def load(self, path: Path | None = None) -> bool:
        """Load a compatible corpus; return ``False`` and keep state on failure."""
        target = Path(path) if path is not None else self.path
        with self._lock:
            try:
                if not target.is_file():
                    return False
                with target.open("rb") as handle:
                    payload = pickle.load(handle)
                if not isinstance(payload, dict):
                    return False
                if (
                    payload.get("version") != INDEX_VERSION
                    or payload.get("tokenizer_version") != tokenizer_fingerprint()
                ):
                    logger.warning("BM25 index %s has an incompatible version", target)
                    return False
                chunk_ids = list(payload["chunk_ids"])
                doc_ids = list(payload["doc_ids"])
                texts = list(payload["texts"])
                if not (len(chunk_ids) == len(doc_ids) == len(texts)):
                    return False
                tokens = [tokenize(text) for text in texts]
                bm25 = BM25Okapi(tokens) if tokens and any(tokens) else None
            except Exception as exc:
                logger.warning("could not load BM25 index %s: %s", target, exc)
                return False
            self.chunk_ids = chunk_ids
            self.doc_ids = doc_ids
            self.texts = texts
            self._tokens = tokens
            self.bm25 = bm25
            return True

    def search(
        self,
        query: str,
        *,
        top_k: int,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Return ``(chunk_id, raw BM25 score)`` sorted desc, ties by id."""
        if top_k <= 0 or doc_ids == []:
            return []
        with self._lock:
            index = self.bm25
            if index is None or not self.chunk_ids:
                return []
            tokens = tokenize(query)
            vocabulary = getattr(index, "idf", {}) or {}
            if not any(token in vocabulary for token in tokens):
                return []
            scores = index.get_scores(tokens)
            allowed = set(doc_ids) if doc_ids is not None else None
            pairs = [
                (chunk_id, float(score))
                for chunk_id, owner, score in zip(
                    self.chunk_ids, self.doc_ids, scores, strict=False
                )
                if allowed is None or owner in allowed
            ]
            pairs.sort(key=lambda pair: (-pair[1], pair[0]))
            return pairs[:top_k]

    def count(self) -> int:
        with self._lock:
            return len(self.chunk_ids)

    def health(self) -> dict[str, object]:
        return {
            "ok": True,
            "chunks": self.count(),
            "path": str(self.path),
            "tokenizer_version": tokenizer_fingerprint(),
            "ready": self.bm25 is not None,
        }
