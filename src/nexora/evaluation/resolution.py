"""Resolve golden chunk ids against the *live* corpus before scoring.

``scripts/build_golden.py`` ingests the samples with deterministic doc ids
(``doc_sample_<hash>``) so the golden JSONL can record reproducible chunk ids of
the form ``doc_sample_<hash>::cNNNN``. A demo seeded through ``seed_demo.py`` or
an API/UI upload gets random doc ids instead, so those golden ids would never
appear in a retrieved ranking and retrieval metrics would collapse to ``0.0``.

The committed ``data/eval/manifest.json`` maps each golden doc id to its source
filename. :class:`ChunkIdResolver` uses that filename to find the live document
(prefer ``ready`` status, then the one with most chunks) and rewrites the suffix
unchanged: ``<golden_doc_id>::c0007`` -> ``<live_doc_id>::c0007``. Chunk *indices*
come from the same chunker and are stable; only the doc-id prefix is portable.

If no manifest is available, the resolver falls back to identity mapping (old,
self-seeded corpora keep working) and records ``manifest_available=False``.
Whenever the repository can enumerate chunks, every mapped id is additionally
checked for existence, so id mismatches can never masquerade as a zero score.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nexora.core.errors import EvaluationError

from .dataset import GoldenCase

#: Manifest written next to the committed golden JSONL by ``build_golden.py``.
DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[3] / "data" / "eval" / "manifest.json"

#: Golden chunk ids end in a zero-padded chunk index produced by the chunker.
_CHUNK_ID_RE = re.compile(r"^(?P<doc>.+)::c(?P<index>\d{4,})$")


@dataclass(frozen=True)
class ResolvedCase:
    """One golden case with its chunk ids rewritten to live ids.

    ``unresolved_ids`` lists the original ids for which no live counterpart was
    found; callers must exclude retrieval metrics for such cases rather than
    scoring them zero.
    """

    case: GoldenCase
    relevant_chunk_ids: list[str]
    unresolved_ids: list[str]

    @property
    def resolved(self) -> bool:
        """True when every relevant chunk id found a live counterpart."""

        return not self.unresolved_ids

    def as_case(self) -> GoldenCase:
        """Return a copy of the golden case carrying the rewritten ids."""

        return self.case.model_copy(update={"relevant_chunk_ids": list(self.relevant_chunk_ids)})


def load_manifest(path: str | Path | None = None) -> Mapping[str, Any] | None:
    """Read the golden manifest; ``None`` means 'not available'.

    A missing file is the documented identity-fallback case. A present but
    malformed manifest is an error: silently ignoring it would recreate the
    wrong-results bug this module exists to prevent.
    """
    manifest_path = Path(path) if path is not None else DEFAULT_MANIFEST_PATH
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(
            f"cannot read golden manifest {manifest_path}: {exc}",
            details={"path": str(manifest_path)},
        ) from exc
    if not isinstance(data, dict):
        raise EvaluationError(
            f"golden manifest {manifest_path} must contain a JSON object",
            details={"path": str(manifest_path)},
        )
    return data


class ChunkIdResolver:
    """Map golden ``<doc>::cNNNN`` ids to ids in the live repository.

    Parameters
    ----------
    repo:
        A repository exposing ``list_documents()``; documents need ``doc_id``,
        ``filename``, ``status`` and ``chunks`` attributes. A repository without
        that method is tolerated when no manifest is supplied (identity mode).
    manifest:
        Parsed ``manifest.json`` mapping, or ``None`` for identity fallback.
    warnings:
        Optional externally owned list to which diagnostics are appended.
    """

    def __init__(
        self,
        repo: Any,
        manifest: Mapping[str, Any] | None = None,
        *,
        warnings: list[str] | None = None,
    ) -> None:
        self.repo = repo
        self.manifest = manifest
        self.manifest_available = manifest is not None
        self.warnings: list[str] = [] if warnings is None else warnings
        self._filename_by_golden_doc: dict[str, str] = {}
        self._live_by_filename: dict[str, Any] = {}
        if self.manifest_available:
            self._index_manifest()

    def _index_manifest(self) -> None:
        documents = (self.manifest or {}).get("documents")
        if not isinstance(documents, Mapping):
            self.warnings.append("golden manifest has no 'documents' map; ids cannot be resolved")
            return
        for doc_id, info in documents.items():
            filename = info.get("filename") if isinstance(info, Mapping) else None
            if isinstance(doc_id, str) and isinstance(filename, str) and filename:
                self._filename_by_golden_doc[doc_id] = filename

        try:
            live_docs = self._list_documents()
        except Exception as exc:  # noqa: BLE001 - diagnostics, never a hard failure
            self.warnings.append(f"cannot list live documents for id resolution: {exc}")
            return
        for golden_doc_id, filename in self._filename_by_golden_doc.items():
            candidates = [doc for doc in live_docs if getattr(doc, "filename", None) == filename]
            if not candidates:
                self.warnings.append(
                    f"no live document matches golden filename {filename!r} "
                    f"(golden doc id {golden_doc_id})"
                )
                continue
            ready = [doc for doc in candidates if getattr(doc, "status", None) == "ready"]
            pool = ready or candidates
            chosen = max(
                pool,
                key=lambda doc: (
                    int(getattr(doc, "chunks", 0) or 0),
                    str(getattr(doc, "doc_id", "")),
                ),
            )
            if len(pool) > 1:
                summary = ", ".join(
                    f"{getattr(doc, 'doc_id', '?')}={getattr(doc, 'chunks', '?')}"
                    for doc in sorted(pool, key=lambda doc: str(getattr(doc, "doc_id", "")))
                )
                self.warnings.append(
                    f"ambiguous live documents named {filename!r}; chose "
                    f"{getattr(chosen, 'doc_id', '?')} with the most chunks "
                    f"({getattr(chosen, 'chunks', '?')}); candidates: {summary}"
                )
            self._live_by_filename[filename] = chosen

    def _list_documents(self) -> list[Any]:
        lister = getattr(self.repo, "list_documents", None)
        if not callable(lister):
            return []
        try:
            return list(lister(limit=100_000))
        except TypeError:  # minimal repo fakes may take no arguments
            return list(lister())

    def _known_chunk_ids(self, chunk_ids: Iterable[str]) -> set[str] | None:
        """Ids that really exist in the repository, or ``None`` if unverifiable.

        ``Repository.get_chunks_by_ids`` is the cheap batch check. Minimal repo
        fakes without it keep the historical trust-the-ids behaviour; the real
        repository makes mismatches detectable even in identity mode.
        """
        getter = getattr(self.repo, "get_chunks_by_ids", None)
        if not callable(getter):
            return None
        unique = list(dict.fromkeys(chunk_ids))
        if not unique:
            return set()
        try:
            chunks = getter(unique)
        except Exception as exc:  # noqa: BLE001 - verification is diagnostic
            self.warnings.append(f"cannot verify golden chunk ids against the live corpus: {exc}")
            return None
        return {str(getattr(chunk, "chunk_id", "")) for chunk in chunks}

    def _resolve_one(self, chunk_id: str) -> str | None:
        match = _CHUNK_ID_RE.fullmatch(chunk_id)
        if match is None:
            return None
        filename = self._filename_by_golden_doc.get(match.group("doc"))
        if filename is None:
            return None
        live_doc = self._live_by_filename.get(filename)
        if live_doc is None:
            return None
        chunk_count = getattr(live_doc, "chunks", None)
        if isinstance(chunk_count, int) and int(match.group("index")) >= chunk_count:
            # The suffix would name a chunk that does not exist in this corpus.
            return None
        return f"{getattr(live_doc, 'doc_id', '')}::c{match.group('index')}"

    def resolve_case(self, case: GoldenCase) -> ResolvedCase:
        """Rewrite every relevant chunk id of *case* to a live id.

        The original id is reported as unresolved when no mapping exists *or*
        when the mapped id is absent from the live repository. That second check
        closes the identity-fallback hole: a mismatched corpus must not score a
        silent zero.
        """
        candidates: list[tuple[str, str | None]] = []
        for chunk_id in case.relevant_chunk_ids:
            live_id = chunk_id if not self.manifest_available else self._resolve_one(chunk_id)
            candidates.append((chunk_id, live_id))
        known = self._known_chunk_ids(live for _, live in candidates if live is not None)

        resolved: list[str] = []
        unresolved: list[str] = []
        for original, live_id in candidates:
            if live_id is None or (known is not None and live_id not in known):
                unresolved.append(original)
            else:
                resolved.append(live_id)
        return ResolvedCase(case, resolved, unresolved)

    def resolve_all(self, cases: Iterable[GoldenCase]) -> list[ResolvedCase]:
        """Resolve a sequence of cases in input order."""

        return [self.resolve_case(case) for case in cases]

    def resolve_ratio(self, cases: Sequence[GoldenCase]) -> float:
        """Fraction of cases whose relevant ids all resolved (1.0 when empty).

        This is a *case-level* coverage ratio, matching the runner's
        ``cases_resolved / cases_total``; a single unresolved id makes its case
        count as unresolved.
        """
        resolved = self.resolve_all(cases)
        if not resolved:
            return 1.0
        return sum(item.resolved for item in resolved) / len(resolved)


__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "ChunkIdResolver",
    "ResolvedCase",
    "load_manifest",
]
