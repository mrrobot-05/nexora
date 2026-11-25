"""Golden dataset evaluation: schema, pure metrics and an async runner."""

from .dataset import DatasetStats, GoldenCase, filter_cases, load_dataset
from .metrics import (
    aggregate,
    answer_containment,
    numeric_agreement,
    per_case_report,
    semantic_answer_similarity,
    semantic_answer_similarity_batch,
)
from .runner import EvalReport, EvaluationRunner, answer_source_fingerprint, contamination_verdict

__all__ = [
    "DatasetStats",
    "EvalReport",
    "EvaluationRunner",
    "answer_source_fingerprint",
    "contamination_verdict",
    "GoldenCase",
    "aggregate",
    "answer_containment",
    "filter_cases",
    "load_dataset",
    "numeric_agreement",
    "per_case_report",
    "semantic_answer_similarity",
    "semantic_answer_similarity_batch",
]
