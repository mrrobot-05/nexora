"""Embedding backend abstraction.

Contract: class EmbeddingBackend with embed(documents: list[str]) -> np.ndarray
and dimension property. Backends: sentence-transformers (BAAI/bge-small-en-v1.5
with normalized vectors for cosine) and a deterministic hashing fallback for
environments without the model. ``auto`` chooses ST when importable else hash.
"""
# TODO(stage-4): implement embedding backends and the auto selector.
