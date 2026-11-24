"""Embedding backends used by both indexing and retrieval.

Two backends are supported:

* ``sentence_transformers`` — local neural embeddings (``BAAI/bge-small-en-v1.5``
  by default). The model is loaded **lazily** on first use so importing this
  module never imports torch or downloads weights.
* ``hash`` — deterministic signed(feature-hashing) with word tokens plus
  character 3-grams. No dependencies, no downloads, useful offline and in CI.

``get_embedder`` caches one instance per ``(backend, model, dimension)`` so the
query side always uses the same representation as the indexing side. The
:func:`embedding_fingerprint` of that pair is stored in the Chroma collection
metadata; querying a collection created with another fingerprint is refused.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from nexora.config import Settings
from nexora.core.errors import NexoraError

logger = logging.getLogger(__name__)

#: BGE query models were trained with this instruction prefix on queries only.
#: It must never be applied to documents (that would corrupt the shared space).
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FINGERPRINT_VERSION = "v1"

_CACHE: dict[tuple[str, str, int], Embedder] = {}
_CACHE_LOCK = threading.Lock()
_AUTO_WARNING_EMITTED = False


@runtime_checkable
class Embedder(Protocol):
    """Minimal contract shared by dense index writers and query embedder."""

    name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents (no query instruction is applied)."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed one query, applying a model-specific instruction if needed."""
        ...

    def is_ready(self) -> bool:
        """Return whether the backend can produce embeddings right now."""
        ...


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def _validate_vectors(vectors: Iterable[list[float]], dimension: int, label: str) -> None:
    """Fail loudly on wrong-sized vectors: Chroma silently corrupts its index."""
    for vector in vectors:
        if len(vector) != dimension:
            raise NexoraError(
                f"{label} produced a {len(vector)}-dimensional vector; expected {dimension}",
                code="embedding_dimension_mismatch",
                details={"actual": len(vector), "expected": dimension},
            )


class HashEmbedder:
    """Dependency-free, deterministic lexical embedder.

    Each lowercased ``\\w+`` token and each padded character 3-gram of a token
    is hashed with BLAKE2b (8-byte digest). The first four bytes choose the
    bucket and the fifth byte chooses the sign; signed aggregation reduces
    collisions. The final vector is L2-normalised. Identical text always
    produces an identical vector, and shared words/grams produce measurable
    lexical similarity.
    """

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise NexoraError(
                "embedding dimension must be positive",
                code="invalid_embedding_dimension",
                details={"dim": dim},
            )
        self.name = "hash"
        self.dimension = int(dim)

    @staticmethod
    def _features(text: str) -> list[tuple[str, float]]:
        features: list[tuple[str, float]] = []
        seen_words: set[str] = set()
        seen_grams: set[str] = set()
        for match in _WORD_RE.finditer(text.lower()):
            word = match.group(0)
            if not word:
                continue
            if word not in seen_words:
                seen_words.add(word)
                features.append((f"w:{word}", 3.0))
            padded = f" {word} "
            for index in range(len(padded) - 2):
                gram = padded[index : index + 3]
                if gram not in seen_grams:
                    seen_grams.add(gram)
                    features.append((f"g:{gram}", 0.2))
        return features

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for feature, weight in self._features(text or ""):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            vector[index] += (1.0 if digest[4] & 1 else -1.0) * weight
        return _l2_normalize(vector)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = [self._embed_one(text) for text in texts]
        _validate_vectors(vectors, self.dimension, "HashEmbedder.embed_documents")
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vector = self._embed_one(text)
        _validate_vectors([vector], self.dimension, "HashEmbedder.embed_query")
        return vector

    def is_ready(self) -> bool:
        return True


class SentenceTransformerEmbedder:
    """Local sentence-transformers backend with lazy model construction."""

    def __init__(
        self,
        model_name: str,
        dim: int,
        batch_size: int,
        device: str = "cpu",
    ) -> None:
        if dim <= 0:
            raise NexoraError(
                "embedding dimension must be positive",
                code="invalid_embedding_dimension",
                details={"dim": dim},
            )
        if batch_size <= 0:
            raise NexoraError(
                "embedding batch size must be positive",
                code="invalid_embedding_batch_size",
                details={"batch_size": batch_size},
            )
        self.name = model_name
        self.dimension = int(dim)
        self.batch_size = int(batch_size)
        self.device = device
        self._model = None  # type: ignore[assignment]

    def _load(self):  # noqa: ANN202 - third-party type deliberately not imported
        """Import and construct the model on first use (never at import time)."""
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:  # ImportError, broken torch, native lib, ...
            raise NexoraError(
                "sentence-transformers is not available",
                code="embedding_backend_unavailable",
                details={"error": str(exc), "model": self.name},
            ) from exc
        try:
            model = SentenceTransformer(self.name, device=self.device)
        except Exception as exc:  # download failures, OOM, corrupt cache, ...
            raise NexoraError(
                f"could not load embedding model {self.name!r}",
                code="embedding_backend_unavailable",
                details={"error": str(exc)[:500], "model": self.name},
            ) from exc
        # sentence-transformers 6.x renamed this method; support both names.
        dimension_getter = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", None
        )
        actual = dimension_getter() if dimension_getter is not None else None
        if actual is not None and int(actual) != self.dimension:
            raise NexoraError(
                f"model {self.name!r} produces {actual}-dimensional vectors; "
                f"configured embedding_dim is {self.dimension}",
                code="embedding_dimension_mismatch",
                details={"actual": actual, "expected": self.dimension, "model": self.name},
            )
        self._model = model
        return model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        try:
            encoded = model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        except Exception as exc:
            raise NexoraError(
                f"embedding failed with model {self.name!r}",
                code="embedding_failed",
                details={"error": str(exc)[:500], "model": self.name},
            ) from exc
        vectors = [[float(value) for value in vector] for vector in encoded]
        _validate_vectors(vectors, self.dimension, "SentenceTransformerEmbedder")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(list(texts))

    def embed_query(self, text: str) -> list[float]:
        query = text
        # BGE retrievers are trained with an asymmetric instruction on queries.
        if "bge" in self.name.lower():
            query = BGE_QUERY_INSTRUCTION + text
        return self._encode([query])[0]

    def is_ready(self) -> bool:
        try:
            self._load()
        except Exception:
            return False
        return True


def _build_sentence_transformer(settings: Settings) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(
        settings.embedding_model,
        settings.embedding_dim,
        settings.embedding_batch_size,
        device="cpu",
    )


def get_embedder(settings: Settings) -> Embedder:
    """Return a cached embedder for ``settings``.

    ``auto`` probes the sentence-transformers backend once; on *any* failure
    (missing package, download error, OOM, dimension mismatch) it logs a single
    warning and uses the hash backend instead. Nothing is imported/downloaded
    until this function (or an embedder method) is called.
    """
    global _AUTO_WARNING_EMITTED
    backend = settings.embedding_backend
    key = (backend, settings.embedding_model, settings.embedding_dim)
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached

        if backend == "hash":
            embedder: Embedder = HashEmbedder(settings.embedding_dim)
        elif backend == "sentence_transformers":
            embedder = _build_sentence_transformer(settings)
            if not embedder.is_ready():
                raise NexoraError(
                    f"embedding backend 'sentence_transformers' is unavailable "
                    f"(model {settings.embedding_model!r})",
                    code="embedding_backend_unavailable",
                    details={"model": settings.embedding_model},
                )
        elif backend == "auto":
            candidate = _build_sentence_transformer(settings)
            try:
                if not candidate.is_ready():
                    raise NexoraError("sentence-transformers model could not be loaded")
                embedder = candidate
            except Exception as exc:
                if not _AUTO_WARNING_EMITTED:
                    logger.warning(
                        "sentence-transformers backend unavailable; falling back to "
                        "deterministic hash embeddings for this process: %s",
                        exc,
                        extra={"backend": "auto", "model": settings.embedding_model},
                    )
                    _AUTO_WARNING_EMITTED = True
                embedder = HashEmbedder(settings.embedding_dim)
        else:  # pragma: no cover - Settings validates the Literal
            raise NexoraError(
                f"unknown embedding backend {backend!r}",
                code="invalid_embedding_backend",
                details={"backend": backend},
            )

        _CACHE[key] = embedder
        return embedder


def reset_embedder_cache() -> None:
    """Forget cached embedders (and the one-shot auto-fallback warning)."""
    global _AUTO_WARNING_EMITTED
    with _CACHE_LOCK:
        _CACHE.clear()
        _AUTO_WARNING_EMITTED = False


def embedding_fingerprint(embedder: Embedder) -> str:
    """Short, stable identifier of the backend + dimension used for vectors.

    Persisted in the Chroma collection metadata. A collection built with a
    different fingerprint cannot be queried with these embeddings.
    """
    payload = f"{embedder.name}|{int(embedder.dimension)}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).hexdigest()[:12]
    return f"{_FINGERPRINT_VERSION}-{digest}"
