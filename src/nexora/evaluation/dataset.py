"""Golden dataset schema, loader and filters.

The golden set is JSONL (one case per line) derived from the real ingestion
pipeline by ``scripts/build_golden.py``.  Every :class:`GoldenCase` field below
mirrors that JSONL schema; unknown keys are tolerated and ignored so the file
can gain diagnostics without breaking older readers.

Malformed input raises :class:`~nexora.core.errors.EvaluationError` whose message
always names the offending *line* and, for schema problems, the offending
*field*.  Duplicate case ids are rejected: they would silently double-weight a
case in the aggregate metrics.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from nexora.core.errors import EvaluationError

#: Field order of the committed ``data/eval/golden.jsonl`` records.
GOLDEN_FIELDS = (
    "id",
    "query",
    "relevant_chunk_ids",
    "relevant_doc_filenames",
    "expected_answer",
    "must_cite_doc_ids",
    "must_cite_filenames",
    "expected_abstain",
    "answerable",
    "difficulty",
    "tags",
    "anchor",
    "notes",
)


class GoldenCase(BaseModel):
    """One evaluation case, matching the golden JSONL schema exactly.

    ``difficulty`` is a plain string; the committed corpus uses ``easy``,
    ``medium`` and ``hard`` but unusual datasets are not rejected here.
    Extra keys (e.g. future diagnostics) are ignored, never persisted.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    query: str
    relevant_chunk_ids: list[str]
    relevant_doc_filenames: list[str]
    expected_answer: str
    must_cite_doc_ids: list[str]
    must_cite_filenames: list[str]
    expected_abstain: bool
    answerable: bool
    difficulty: str
    tags: list[str]
    anchor: str
    notes: str


class DatasetStats(BaseModel):
    """Coverage summary: total cases plus counts by difficulty, tag and doc."""

    cases: int = 0
    answerable: int = 0
    abstain: int = 0
    by_difficulty: dict[str, int] = {}
    by_tag: dict[str, int] = {}
    by_doc: dict[str, int] = {}
    chunk_refs: int = 0
    unique_chunk_ids: int = 0

    @classmethod
    def from_cases(cls, cases: Iterable[GoldenCase]) -> DatasetStats:
        """Count each case once per difficulty, once per tag and once per doc.

        A case listing two relevant documents contributes one to each document's
        count; a case with several tags contributes one to each tag.  This makes
        the totals directly comparable with the coverage table in
        ``docs/CORPUS.md``.
        """
        by_difficulty: Counter[str] = Counter()
        by_tag: Counter[str] = Counter()
        by_doc: Counter[str] = Counter()
        chunk_ids: set[str] = set()
        chunk_refs = 0
        answerable = 0
        abstain = 0
        total = 0
        for case in cases:
            total += 1
            by_difficulty[case.difficulty] += 1
            by_tag.update(case.tags)
            by_doc.update(case.relevant_doc_filenames)
            chunk_ids.update(case.relevant_chunk_ids)
            chunk_refs += len(case.relevant_chunk_ids)
            if case.expected_abstain:
                abstain += 1
            else:
                answerable += 1
        return cls(
            cases=total,
            answerable=answerable,
            abstain=abstain,
            by_difficulty=dict(by_difficulty),
            by_tag=dict(by_tag),
            by_doc=dict(by_doc),
            chunk_refs=chunk_refs,
            unique_chunk_ids=len(chunk_ids),
        )


def summarize(cases: Iterable[GoldenCase]) -> DatasetStats:
    """Alias for :meth:`DatasetStats.from_cases`."""
    return DatasetStats.from_cases(cases)


def _dataset_error(path: Path, line: int, detail: str, **extra: Any) -> EvaluationError:
    return EvaluationError(
        f"golden dataset {path} line {line}: {detail}",
        details={"path": str(path), "line": line, **extra},
    )


def load_dataset(path: str | Path) -> list[GoldenCase]:
    """Read and validate a golden JSONL file.

    Blank lines are ignored; all other lines must contain one JSON object that
    validates as :class:`GoldenCase`.  Ids must be unique.  Validation failures
    raise :class:`EvaluationError` with the line number and field name.
    """
    dataset_path = Path(path)
    try:
        text = dataset_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EvaluationError(
            f"cannot read golden dataset {dataset_path}: {exc}",
            details={"path": str(dataset_path)},
        ) from exc

    cases: list[GoldenCase] = []
    seen: dict[str, int] = {}
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise _dataset_error(
                dataset_path,
                line_number,
                f"invalid JSON: {exc.msg}",
                column=exc.colno,
            ) from exc
        if not isinstance(record, dict):
            raise _dataset_error(
                dataset_path, line_number, "expected a JSON object, got a JSON array or scalar"
            )
        try:
            case = GoldenCase.model_validate(record)
        except ValidationError as exc:
            parts: list[str] = []
            first_field = ""
            for error in exc.errors():
                location = error.get("loc", ())
                field = str(location[0]) if location else "<record>"
                if not first_field:
                    first_field = field
                parts.append(f"field '{field}': {error.get('msg', 'invalid value')}")
            raise _dataset_error(
                dataset_path,
                line_number,
                "; ".join(parts),
                field=first_field,
            ) from exc
        if case.id in seen:
            raise _dataset_error(
                dataset_path,
                line_number,
                f"duplicate case id {case.id!r} (first seen on line {seen[case.id]})",
                field="id",
                case_id=case.id,
            )
        seen[case.id] = line_number
        cases.append(case)
    return cases


def filter_cases(
    cases: Sequence[GoldenCase],
    *,
    tags: Iterable[str] | None = None,
    difficulties: Iterable[str] | None = None,
    limit: int | None = None,
    ids: Iterable[str] | None = None,
) -> list[GoldenCase]:
    """Filter cases while preserving their original order.

    ``tags`` uses OR semantics (a case matches if it carries *any* requested
    tag); ``difficulties`` and ``ids`` use membership semantics.  ``limit`` is
    applied last, so it bounds the number of *matching* cases.  A non-positive
    limit returns an empty list.
    """
    wanted_tags = frozenset(tags) if tags is not None else None
    wanted_difficulties = frozenset(difficulties) if difficulties is not None else None
    wanted_ids = frozenset(ids) if ids is not None else None

    selected = [
        case
        for case in cases
        if (wanted_tags is None or wanted_tags.intersection(case.tags))
        and (wanted_difficulties is None or case.difficulty in wanted_difficulties)
        and (wanted_ids is None or case.id in wanted_ids)
    ]
    if limit is None:
        return selected
    return selected[: max(0, int(limit))]


__all__ = [
    "GOLDEN_FIELDS",
    "DatasetStats",
    "GoldenCase",
    "filter_cases",
    "load_dataset",
    "summarize",
]
