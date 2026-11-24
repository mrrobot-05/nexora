"""Golden dataset evaluation: schema, pure metrics and an async runner."""

from .dataset import DatasetStats, GoldenCase, filter_cases, load_dataset
from .metrics import aggregate, per_case_report
from .runner import EvalReport, EvaluationRunner

__all__ = [
    "DatasetStats",
    "EvalReport",
    "EvaluationRunner",
    "GoldenCase",
    "aggregate",
    "filter_cases",
    "load_dataset",
    "per_case_report",
]
