"""Pure, Streamlit-free presentation helpers shared by the UI and its tests.

These functions do not touch Streamlit's runtime, so they can be imported and
tested in a plain interpreter. Anything that formats untrusted model or
document text escapes it before it reaches an HTML string.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import pandas as pd

_MARKER_RE = re.compile(r"\[(\d+)\]")


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    return {}


def _field(value: Any, name: str, default: Any = None) -> Any:
    """Read a field from a mapping or a small dataclass-like object."""
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _safe_number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _source_label(citation: Any, index: int) -> str:
    filename = str(_field(citation, "filename", "") or "source")
    page = _field(citation, "page", None)
    section = _field(citation, "section", None)
    parts = [filename]
    if page:
        parts.append(f"p. {page}")
    if section:
        parts.append(str(section))
    return " · ".join(parts) + f" (source {index})"


def render_markers_to_html(answer: str, citations: Sequence[Any]) -> str:
    """Escape ``answer`` and turn known ``[n]`` markers into HTML chips.

    The entire answer is escaped first, so model text can never inject markup.
    Only markers whose index exists in ``citations`` become chips; unknown
    markers stay as literal ``[n]`` text. Adjacent markers produce adjacent
    chips with no separator.
    """
    escaped = html.escape(str(answer or ""))
    by_index: dict[int, Any] = {}
    for citation in citations or []:
        index = int(_safe_number(_field(citation, "index", 0)))
        if index > 0:
            by_index[index] = citation

    def replace(match: re.Match[str]) -> str:
        index = int(match.group(1))
        citation = by_index.get(index)
        if citation is None:
            return match.group(0)
        label = html.escape(_source_label(citation, index), quote=True)
        return (
            f'<sup class="nx-cite" title="{label}" aria-label="Source {index}" '
            f'role="button" tabindex="0">{index}</sup>'
        )

    return _MARKER_RE.sub(replace, escaped)


def format_bytes(value: Any) -> str:
    """Human-readable size; ``None``/invalid/negative values become an em dash."""
    if value is None or isinstance(value, bool):
        return "—"
    try:
        size = float(value)
    except (TypeError, ValueError):
        return "—"
    if size < 0:
        return "—"
    units = ("B", "KB", "MB", "GB", "TB")
    for unit in units:
        if size < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} PB"  # pragma: no cover - unreachable, keeps type checkers calm


def status_tone(status: Any) -> str:
    """Map a document status to a CSS/badge tone token."""
    value = str(status or "").strip().lower()
    if value == "ready":
        return "success"
    if value in {"pending", "processing"}:
        return "warning"
    if value in {"failed", "error"}:
        return "error"
    return "neutral"


def confidence_label(value: Any) -> str:
    """Band a 0..1 confidence score: <0.4 low, <0.7 medium, else high."""
    score = _safe_number(value)
    if score < 0.4:
        return "low"
    if score < 0.7:
        return "medium"
    return "high"


def build_trace_dataframe(trace: Any) -> pd.DataFrame:
    """Return node/duration_ms/status rows sorted by descending duration."""
    frame = pd.DataFrame(columns=["node", "duration_ms", "status"])
    data = _as_mapping(trace)
    graph = _as_mapping(data.get("graph"))
    rows: list[dict[str, Any]] = []
    for node, payload in graph.items():
        detail = _as_mapping(payload)
        rows.append(
            {
                "node": str(node),
                "duration_ms": _safe_number(detail.get("duration_ms")),
                "status": str(detail.get("status") or ""),
            }
        )
    if not rows:
        return frame
    frame = pd.DataFrame(rows, columns=["node", "duration_ms", "status"])
    return frame.sort_values("duration_ms", ascending=False).reset_index(drop=True)


def summarise_validation(validation: Any) -> list[str]:
    """Turn a validation dict into short, human-readable diagnostics."""
    data = _as_mapping(validation)
    lines: list[str] = []
    if data.get("citation_parse_ok") is False:
        lines.append("Citation markers could not be parsed.")
    if "quote_match_ratio" in data:
        ratio = max(0.0, min(1.0, _safe_number(data.get("quote_match_ratio"))))
        lines.append(f"Quote verification: {ratio:.0%} of quotes matched.")
    if "unsupported_claim_ratio" in data:
        ratio = max(0.0, min(1.0, _safe_number(data.get("unsupported_claim_ratio"))))
        if ratio > 0:
            lines.append(f"Unsupported claims: {ratio:.0%} of the answer.")
    if data.get("injection_detected"):
        lines.append("Prompt injection was detected in retrieved text.")
    for reason in data.get("reasons", []) or []:
        text = str(reason).strip()
        if text:
            lines.append(text)
    if not lines:
        if data.get("passed") is False:
            lines.append("Validation failed; no reason was supplied.")
        elif data:
            lines.append("All validation checks passed.")
    return lines


def provider_tone(provider: Any) -> str:
    """Map provider availability/cooldown/health to a tone token."""
    data = _as_mapping(provider)
    if not data.get("available"):
        return "neutral"
    cooldown = _safe_number(data.get("cooldown_remaining_s"))
    if cooldown > 0:
        return "warning"
    if data.get("healthy"):
        return "success"
    return "warning"


def prune_doc_filter(
    selected_ids: Iterable[Any] | None,
    existing_ids: Iterable[Any] | None,
) -> list[str]:
    """Keep known document ids once each, preserving the selection order.

    A document filter can outlive the document it refers to. Passing the
    persisted selection through this helper drops deleted ids (so retrieval
    never filters on an id that cannot match) and collapses duplicates without
    reordering the ids the user still wants. Missing values are tolerated.
    """
    existing = {str(doc_id) for doc_id in existing_ids or ()}
    kept: list[str] = []
    seen: set[str] = set()
    for item in selected_ids or ():
        doc_id = str(item)
        if doc_id in existing and doc_id not in seen:
            seen.add(doc_id)
            kept.append(doc_id)
    return kept


def keys_for_deleted_doc(doc_id: Any) -> list[str]:
    """Session-state keys owned by one document, to purge when it is deleted."""
    suffix = str(doc_id)
    return [
        f"nx_chunks_{suffix}",
        f"nx_confirm_delete_{suffix}",
        f"nx_delete_{suffix}",
        f"nx_load_chunks_{suffix}",
    ]


__all__ = [
    "build_trace_dataframe",
    "confidence_label",
    "format_bytes",
    "keys_for_deleted_doc",
    "provider_tone",
    "prune_doc_filter",
    "render_markers_to_html",
    "status_tone",
    "summarise_validation",
]
