"""Streamlit UI entrypoint for Nexora.

Chat-like query interface, document upload panel, source/citation viewer and
evaluation view. Talks to the FastAPI service through ``frontend.api_client``
over HTTP only; no backend code is imported and no shell commands are run.
"""

from __future__ import annotations

import html
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import asdict
from typing import Any, TypeVar

import pandas as pd
import streamlit as st

try:  # package import (pytest / `python -m streamlit run` from the repo root)
    from frontend.api_client import DEFAULT_BASE_URL, ApiError, NexoraClient, QueryResult
    from frontend.ui_helpers import (
        build_trace_dataframe,
        confidence_label,
        format_bytes,
        keys_for_deleted_doc,
        provider_tone,
        prune_doc_filter,
        render_markers_to_html,
        status_tone,
        summarise_validation,
    )
except ModuleNotFoundError:  # pragma: no cover - `streamlit run frontend/app.py`
    from api_client import DEFAULT_BASE_URL, ApiError, NexoraClient, QueryResult
    from ui_helpers import (
        build_trace_dataframe,
        confidence_label,
        format_bytes,
        keys_for_deleted_doc,
        provider_tone,
        prune_doc_filter,
        render_markers_to_html,
        status_tone,
        summarise_validation,
    )

T = TypeVar("T")

BADGE_TONES = {
    "success": "green",
    "warning": "orange",
    "error": "red",
    "neutral": "gray",
}
EVAL_METRICS = (
    ("Recall@k", ("recall@k", "recall_at_k", "recall")),
    ("MRR", ("mrr", "mean_reciprocal_rank")),
    ("nDCG@k", ("ndcg@k", "ndcg_at_k", "ndcg")),
    ("Faithfulness", ("faithfulness",)),
    ("Citation precision", ("citation_precision", "precision")),
    ("Citation recall", ("citation_recall", "recall_citations")),
    ("Abstention accuracy", ("abstention_accuracy", "abstain_accuracy")),
)
DOCUMENT_COLUMNS = ("Filename", "Status", "Pages", "Chunks", "Size", "Created")
STALE_FILTER_MESSAGE = (
    "That filter referred to a deleted document; filtering by the remaining documents"
)
DEGRADED_ANSWER_MESSAGE = (
    "All LLM providers failed; this response was produced by a deterministic fallback "
    "and should not be trusted as an answer."
)

INK_CSS = """
:root {
  --nx-bg: #0b0f14;
  --nx-panel: #111823;
  --nx-border: #1e2a3a;
  --nx-accent: #5eead4;
  --nx-accent-2: #38bdf8;
  --nx-warning: #fbbf24;
  --nx-error: #f87171;
  --nx-muted: #94a3b8;
  --nx-text: #e2e8f0;
}
.stApp {
  background: var(--nx-bg);
  color: var(--nx-text);
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
}
.stApp [data-testid="stSidebar"] {
  background-color: #0d131c;
  border-right: 1px solid var(--nx-border);
}
.stApp [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.35rem; }
.stApp [data-testid="stMetricValue"] {
  color: var(--nx-accent);
  font-weight: 650;
  font-variant-numeric: tabular-nums;
}
.stApp [data-testid="stMetricLabel"] { color: var(--nx-muted); }
.stApp .stButton > button,
.stApp [data-testid="stDownloadButton"] > button {
  background: var(--nx-panel);
  border: 1px solid var(--nx-border);
  border-radius: 10px;
  color: var(--nx-text);
  transition: border-color 120ms ease, color 120ms ease, background 120ms ease;
}
.stApp .stButton > button:hover,
.stApp [data-testid="stDownloadButton"] > button:hover {
  border-color: var(--nx-accent);
  color: var(--nx-accent);
}
.stApp button[kind="primary"] {
  background: var(--nx-accent) !important;
  border-color: var(--nx-accent) !important;
  color: #071014 !important;
  font-weight: 650;
}
.stApp [data-testid="stTabs"] [role="tab"] {
  border-radius: 10px 10px 0 0;
  color: var(--nx-muted);
}
.stApp [data-testid="stTabs"] [aria-selected="true"] {
  color: var(--nx-accent);
  border-bottom: 2px solid var(--nx-accent);
}
.stApp [data-testid="stExpander"] {
  background: var(--nx-panel) !important;
  border: 1px solid var(--nx-border) !important;
  border-radius: 12px !important;
}
.stApp [data-testid="stChatMessage"] {
  background: var(--nx-panel);
  border: 1px solid var(--nx-border);
  border-radius: 12px;
  padding: 0.5rem 0.75rem;
}
.stApp [data-testid="stChatInput"] textarea {
  background: var(--nx-panel);
  border: 1px solid var(--nx-border);
  border-radius: 12px;
  color: var(--nx-text);
}
.stApp [data-testid="stDataFrame"] { border: 1px solid var(--nx-border); border-radius: 12px; }
.stApp hr { border-color: var(--nx-border); }
.stApp .nx-brand { display: flex; align-items: baseline; gap: 0.5rem; font-weight: 700; }
.stApp .nx-brand-mark { color: var(--nx-accent); font-size: 1.6rem; line-height: 1; }
.stApp .nx-version { color: var(--nx-muted); font-size: 0.75rem; font-weight: 500; }
.stApp .nx-card {
  background: var(--nx-panel);
  border: 1px solid var(--nx-border);
  border-radius: 12px;
  margin: 0.5rem 0;
  padding: 0.9rem 1.05rem;
}
.stApp .nx-card--error { border-color: rgba(248, 113, 113, 0.5); }
.stApp .nx-card-title { color: var(--nx-text); font-weight: 650; margin-bottom: 0.35rem; }
.stApp .nx-muted { color: var(--nx-muted); font-size: 0.85rem; }
.stApp .nx-hint { color: var(--nx-warning); font-size: 0.85rem; margin-top: 0.5rem; }
.stApp .nx-list-row {
  display: flex;
  align-items: center;
  gap: 0.35rem;
  font-size: 0.85rem;
  padding: 0.12rem 0;
}
.stApp .nx-list-row .nx-name {
  flex: 1 1 auto;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.stApp .nx-dot {
  background: var(--nx-muted);
  border-radius: 50%;
  display: inline-block;
  flex: 0 0 auto;
  height: 8px;
  width: 8px;
}
.stApp .nx-dot--success { background: var(--nx-accent); }
.stApp .nx-dot--warning { background: var(--nx-warning); }
.stApp .nx-dot--error { background: var(--nx-error); }
.stApp .nx-cite {
  background: rgba(94, 234, 212, 0.12);
  border: 1px solid rgba(94, 234, 212, 0.45);
  border-radius: 6px;
  color: var(--nx-accent);
  cursor: pointer;
  font-size: 0.72em;
  font-weight: 650;
  margin: 0 1px;
  padding: 0 4px;
  text-decoration: none;
  vertical-align: super;
}
.stApp .nx-cite:hover { background: rgba(94, 234, 212, 0.24); }
@media (prefers-reduced-motion: reduce) {
  .stApp .stButton > button { transition: none; }
}
"""


@st.cache_resource(show_spinner=False)
def get_client() -> NexoraClient:
    """One cached client per Streamlit process (never one per rerun)."""
    base_url = os.getenv("NEXORA_API_BASE_URL", DEFAULT_BASE_URL)
    api_key = os.getenv("NEXORA_API_KEY") or None
    return NexoraClient(base_url=base_url, api_key=api_key)


def _render_error(exc: ApiError, label: str) -> None:
    """Render at most one error card per rerun, without a stack trace."""
    if st.session_state.get("nx_api_error_shown"):
        return
    st.session_state["nx_api_error_shown"] = True
    if exc.code == "connection_error":
        st.markdown(
            '<div class="nx-card nx-card--error">'
            '<div class="nx-card-title">Nexora API is unreachable</div>'
            f'<div class="nx-muted">{html.escape(exc.message)}</div>'
            '<div class="nx-hint">Start the backend, then refresh this page:</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.code("make dev", language="bash")
        return
    st.markdown(
        '<div class="nx-card nx-card--error">'
        f'<div class="nx-card-title">{html.escape(label)} failed</div>'
        f'<div class="nx-muted">{html.escape(exc.message)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def safe_call(label: str, fn: Callable[[], T]) -> T | None:
    """Guard an API call: show a readable error card and return None."""
    try:
        return fn()
    except ApiError as exc:
        _render_error(exc, label)
    except Exception as exc:  # pragma: no cover - last-resort guard for the UI
        _render_error(ApiError(0, "unexpected_error", f"{label}: {exc}"), label)
    return None


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "nx_messages": [],
        "nx_top_k": 6,
        "nx_doc_filter": [],
        "nx_uploaded_seen": [],
        "nx_documents": [],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _health_state(health: dict[str, Any] | None) -> tuple[str, str, str]:
    """Return (badge label, badge colour, hover reason)."""
    if not health:
        return "Offline", "red", "The API did not return a health payload. Is uvicorn running?"
    status = str(health.get("status") or "").lower()
    if status != "ok":
        return "Degraded", "orange", f"Health status: {status or 'unknown'}"
    detail = (
        f"v{health.get('version', '0.1.0')} · {health.get('documents', 0)} documents · "
        f"{health.get('chunks', 0)} chunks · embedder: {health.get('embedder', 'unknown')}"
    )
    available = (
        health.get("llm", {}).get("available", []) if isinstance(health.get("llm"), dict) else []
    )
    if available:
        detail += f" · LLM: {', '.join(str(item) for item in available)}"
    return "Online", "green", detail


def _badge_color(tone: str) -> str:
    return BADGE_TONES.get(tone, "gray")


def render_sidebar(
    health: dict[str, Any] | None,
    documents: list[Any],
    info: Any | None,
) -> None:
    """Brand, status, index counters, quick lists and conversation reset."""
    version = (health or {}).get("version") or getattr(info, "version", "") or "0.1.0"
    st.sidebar.markdown(
        '<div class="nx-brand"><span class="nx-brand-mark">◈</span>'
        f'<span>Nexora</span><span class="nx-version">v{html.escape(str(version))}</span></div>',
        unsafe_allow_html=True,
    )
    label, colour, reason = _health_state(health)
    st.sidebar.badge(f"● {label}", color=colour, help=reason)

    stats = health or {}
    doc_column, chunk_column = st.sidebar.columns(2)
    doc_column.metric("Documents", int(stats.get("documents", len(documents)) or 0))
    chunk_column.metric("Chunks", int(stats.get("chunks", 0) or 0))

    st.sidebar.markdown("**Documents**")
    if documents:
        rows = []
        for doc in documents[:8]:
            tone = status_tone(doc.status)
            rows.append(
                '<div class="nx-list-row">'
                f'<span class="nx-dot nx-dot--{tone}" title="{html.escape(str(doc.status))}"></span>'
                f'<span class="nx-name" title="{html.escape(str(doc.filename))}">'
                f"{html.escape(str(doc.filename))}</span>"
                f'<span class="nx-muted">{html.escape(str(doc.status))}</span>'
                "</div>"
            )
        st.sidebar.markdown("".join(rows), unsafe_allow_html=True)
        if len(documents) > 8:
            st.sidebar.caption(f"+ {len(documents) - 8} more in the Documents tab")
    else:
        st.sidebar.caption("No documents indexed yet.")

    st.sidebar.markdown("**Providers**")
    providers = getattr(info, "providers", []) or []
    if providers:
        for provider in providers:
            name = str(provider.get("name", "unknown"))
            cooldown = float(provider.get("cooldown_remaining_s") or 0)
            hint = (
                f"available={provider.get('available')}, healthy={provider.get('healthy')}, "
                f"cooldown={cooldown:.0f}s"
            )
            st.sidebar.badge(
                name,
                color=_badge_color(provider_tone(provider)),
                help=hint,
            )
    elif health:
        st.sidebar.caption("Provider details unavailable.")

    if st.sidebar.button("Clear conversation", width="stretch"):
        st.session_state["nx_messages"] = []
        st.toast("Conversation cleared")


def render_answer_with_citations(answer: str, citations: list[Any]) -> None:
    """Render escaped answer text with safe, clickable-looking citation chips."""
    st.markdown(render_markers_to_html(answer, citations), unsafe_allow_html=True)


def _render_answer(result: QueryResult, client: NexoraClient) -> None:
    """Render one assistant turn: answer, confidence, sources and trace."""
    if result.degraded:
        st.warning(DEGRADED_ANSWER_MESSAGE, icon="⚠️")
    render_answer_with_citations(result.answer, result.citations)
    confidence = max(0.0, min(1.0, result.confidence))
    st.progress(confidence, text=f"Confidence {confidence:.0%} · {confidence_label(confidence)}")
    if result.abstained:
        st.warning(
            "The system abstained: there was not enough reliable evidence to answer this question."
        )
    st.caption(f"Trace {result.trace_id} · {result.latency_ms:.0f} ms")

    with st.expander(f"Sources ({len(result.citations)})", expanded=False):
        if not result.citations:
            st.caption("No sources were cited for this answer.")
        for citation in result.citations:
            location = " · ".join(
                part
                for part in (
                    f"page {citation.page}" if citation.page else None,
                    citation.filename or None,
                )
                if part
            )
            heading = f"**[{citation.index}]** {location or 'source'}"
            st.markdown(heading)
            quote = citation.quote or "(no quote recorded)"
            st.markdown("\n".join(f"> {line}" for line in quote.splitlines()) or f"> {quote}")

    with st.expander("Trace", expanded=False):
        trace_key = f"nx_trace_{result.trace_id}"
        if st.button("Load trace", key=f"{trace_key}_button"):
            trace = safe_call("Trace", lambda trace_id=result.trace_id: client.get_trace(trace_id))
            if trace is not None:
                st.session_state[trace_key] = trace
        trace = st.session_state.get(trace_key)
        if trace is None:
            st.caption("Load the trace to inspect per-node timings and validation.")
        else:
            frame = build_trace_dataframe(trace)
            if not frame.empty:
                try:
                    st.bar_chart(
                        frame,
                        x="node",
                        y="duration_ms",
                        horizontal=True,
                        sort=False,
                        height="stretch",
                    )
                except TypeError:  # pragma: no cover - defensive on older Streamlit
                    st.bar_chart(frame.set_index("node")["duration_ms"])
            else:
                st.caption("No node timings were recorded for this trace.")
        validation = _as_mapping(trace.get("validation")) if trace else {}
        diagnostics = summarise_validation(validation)
        if result.abstained:
            # Show why this answer was refused even before the trace is loaded.
            for reason in _as_mapping(result.validation).get("reasons", []) or []:
                text = str(reason).strip()
                if text and text not in diagnostics:
                    diagnostics.append(text)
        if diagnostics:
            st.markdown("**Validation**")
            for line in diagnostics:
                st.caption(f"• {line}")


def _as_mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _filter_ids(selected: Any, documents: list[Any]) -> list[str]:
    """Normalise filter values to document ids (older sessions stored labels)."""
    label_to_id = {f"{doc.filename} · {str(doc.doc_id)[:8]}": str(doc.doc_id) for doc in documents}
    return [str(label_to_id.get(str(item), str(item))) for item in (selected or [])]


def _prune_stale_filter(documents: list[Any]) -> None:
    """Drop deleted ids from the filter before any widget is instantiated.

    Mutating a widget's session-state key after that widget has been created in
    the same run raises in Streamlit, so this must run from ``main`` (right
    after documents are refreshed), never from a button handler.
    """
    existing = {str(doc.doc_id) for doc in documents}
    current = _filter_ids(st.session_state.get("nx_doc_filter"), documents)
    pruned = prune_doc_filter(current, existing)
    if pruned == current:
        return
    st.session_state["nx_doc_filter"] = pruned
    if any(item not in existing for item in current):
        st.toast(STALE_FILTER_MESSAGE)


def render_ask_tab(client: NexoraClient, documents: list[Any]) -> None:
    """Chat interface with a persisted top-k slider and document filter."""
    st.subheader("Ask", anchor="ask")
    with st.container(border=True):
        top_column, filter_column = st.columns([1, 3])
        top_column.slider("Top-k results", min_value=1, max_value=20, key="nx_top_k")
        options = [str(doc.doc_id) for doc in documents]
        labels = {str(doc.doc_id): f"{doc.filename} · {str(doc.doc_id)[:8]}" for doc in documents}
        filter_column.multiselect(
            "Filter documents",
            options=options,
            format_func=lambda value: labels.get(str(value), str(value)),
            key="nx_doc_filter",
            disabled=not options,
            help="Leave empty to search every indexed document.",
        )

    for message in list(st.session_state["nx_messages"]):
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                _render_answer(QueryResult.from_dict(message["result"]), client)

    prompt = st.chat_input("Ask a grounded question about your documents…")
    if not prompt:
        return
    # Defensive: never send a filter id for a document that has been deleted.
    existing = {str(doc.doc_id) for doc in documents}
    raw_ids = _filter_ids(st.session_state.get("nx_doc_filter"), documents)
    doc_ids = prune_doc_filter(raw_ids, existing)
    if any(item not in existing for item in raw_ids):
        st.toast(STALE_FILTER_MESSAGE)
    st.session_state["nx_messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving evidence and generating an answer…"):
            result = safe_call(
                "Query",
                lambda: client.query(
                    prompt,
                    top_k=int(st.session_state["nx_top_k"]),
                    doc_ids=doc_ids or None,
                ),
            )
        if result is None:
            st.caption("No answer was returned.")
            return
        st.session_state["nx_messages"].append({"role": "assistant", "result": asdict(result)})
        _render_answer(result, client)


def _upload_constraints(info: Any | None) -> tuple[list[str], int]:
    settings = getattr(info, "settings", {}) or {}
    raw_extensions = settings.get("allowed_extensions") or ""
    extensions = (
        raw_extensions.split(",") if isinstance(raw_extensions, str) else list(raw_extensions)
    )
    allowed = sorted(
        {str(item).strip().lstrip(".").lower() for item in extensions if str(item).strip()}
    )
    try:
        max_mb = int(settings.get("max_upload_mb", 25))
    except (TypeError, ValueError):
        max_mb = 25
    return allowed, max(max_mb, 1)


def _render_onboarding(title: str, command: str) -> None:
    st.markdown(
        '<div class="nx-card">'
        f'<div class="nx-card-title">{html.escape(title)}</div>'
        '<div class="nx-muted">Run this from the repository root, then refresh the page.</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.code(command, language="bash")


def render_documents_tab(client: NexoraClient, documents: list[Any], info: Any | None) -> None:
    """Upload, browse, delete and lazily inspect document chunks."""
    st.subheader("Documents", anchor="documents")
    allowed, max_mb = _upload_constraints(info)
    extensions_label = ", ".join(f".{ext}" for ext in allowed) or "server defaults"
    st.caption(f"Allowed: {html.escape(extensions_label)} · Maximum size: {max_mb} MB")

    tags = st.text_input("Tags for new uploads (comma separated)", key="nx_tags")
    uploads = st.file_uploader(
        "Drop documents here",
        type=allowed or None,
        accept_multiple_files=True,
        max_upload_size=max_mb * 1024 * 1024,
        key="nx_uploader",
        help=f"Up to {max_mb} MB per file; {extensions_label}",
    )
    if uploads:
        seen: list[str] = st.session_state["nx_uploaded_seen"]
        changed = False
        deduped_ids: list[str] = []
        for upload in uploads:
            marker = f"{upload.name}:{upload.size}"
            if marker in seen:
                continue
            progress = st.progress(0.0, text=f"Uploading {upload.name}…")
            response = safe_call(
                "Upload",
                lambda item=upload, tag_text=tags: client.upload_document(
                    item.getvalue(), item.name, tag_text
                ),
            )
            progress.progress(1.0, text=f"Processed {upload.name}")
            seen.append(marker)
            changed = True
            if response is None:
                continue
            if response.get("dedupe"):
                st.toast(f"Already indexed: {upload.name}")
                # A deduped document can have stale per-document state (e.g. an
                # earlier delete followed by a re-upload of the same digest).
                deduped_id = str(_as_mapping(response.get("document")).get("doc_id") or "")
                if deduped_id:
                    deduped_ids.append(deduped_id)
            else:
                st.toast(f"Uploaded {upload.name} · {response.get('chunks', 0)} chunks")
        if changed:
            st.session_state["nx_documents"] = safe_call("Documents", client.list_documents) or []
            for doc_id in deduped_ids:
                for key in keys_for_deleted_doc(doc_id):
                    st.session_state.pop(key, None)
            st.rerun()

    if not documents:
        _render_onboarding("No documents indexed yet", "make demo")
        return

    rows = [
        {
            "Filename": doc.filename,
            "Status": doc.status,
            "Pages": doc.pages,
            "Chunks": doc.chunks,
            "Size": format_bytes(doc.size_bytes),
            "Created": doc.created_at,
        }
        for doc in documents
    ]
    st.dataframe(
        pd.DataFrame(rows, columns=list(DOCUMENT_COLUMNS)),
        hide_index=True,
        width="stretch",
    )

    with st.expander("Manage documents", expanded=False):
        for doc in documents:
            with st.container(border=True):
                left, right = st.columns([4, 1])
                left.markdown(f"**{doc.filename}**")
                left.caption(
                    f"{doc.chunks} chunks · {format_bytes(doc.size_bytes)} · {doc.doc_id[:12]}"
                )
                right.badge(doc.status, color=_badge_color(status_tone(doc.status)))
                confirm_key = f"nx_confirm_delete_{doc.doc_id}"
                confirmed = st.checkbox(f"Confirm deletion of {doc.filename}", key=confirm_key)
                if st.button(
                    "Delete",
                    key=f"nx_delete_{doc.doc_id}",
                    disabled=not confirmed,
                ):
                    deleted = safe_call(
                        "Delete document",
                        lambda doc_id=doc.doc_id: client.delete_document(doc_id),
                    )
                    if deleted is not None:
                        st.toast(f"Deleted {doc.filename}")
                        remaining = safe_call("Documents", client.list_documents) or []
                        st.session_state["nx_documents"] = remaining
                        for key in keys_for_deleted_doc(doc.doc_id):
                            st.session_state.pop(key, None)
                        # main() prunes nx_doc_filter against `remaining` on the
                        # next rerun, before the multiselect is instantiated.
                        st.rerun()
            with st.expander(f"View chunks ({doc.chunks})", expanded=False):
                if st.button("Load chunks", key=f"nx_load_chunks_{doc.doc_id}"):
                    chunks = safe_call(
                        "Chunks", lambda doc_id=doc.doc_id: client.list_chunks(doc_id)
                    )
                    if chunks is not None:
                        st.session_state[f"nx_chunks_{doc.doc_id}"] = chunks
                chunks = st.session_state.get(f"nx_chunks_{doc.doc_id}")
                if chunks is None:
                    st.caption("Chunks are fetched on demand.")
                elif not chunks:
                    st.caption("No chunks are stored for this document.")
                for chunk in chunks or []:
                    st.caption(
                        f"#{chunk.get('chunk_index', '—')} · "
                        f"page {chunk.get('page') or '—'} · "
                        f"{chunk.get('section') or 'no section'} · "
                        f"{chunk.get('token_count', '—')} tokens"
                    )
                    st.markdown(chunk.get("text", ""))


def _metric_value(metrics: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        if key in metrics:
            try:
                return f"{float(metrics[key]):.3f}"
            except (TypeError, ValueError):
                return str(metrics[key])
    return "—"


def _case_colour(value: Any) -> str:
    text = str(value)
    if text == "PASS":
        return "color: #5eead4; font-weight: 600"
    if text == "FAIL":
        return "color: #f87171; font-weight: 600"
    return ""


def _case_frame(per_item: list[Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for item in per_item:
        data = dict(item) if isinstance(item, Mapping) else {}
        row = {
            str(key): value
            for key, value in data.items()
            if isinstance(value, (str, int, float, bool)) or value is None
        }
        passed = data.get("passed", data.get("pass"))
        if passed is True or str(passed).lower() in {"true", "pass", "passed"}:
            row["result"] = "PASS"
        elif passed is False or str(passed).lower() in {"false", "fail", "failed"}:
            row["result"] = "FAIL"
        else:
            row["result"] = "—"
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["query", "result"])
    return pd.DataFrame(rows)


def render_evaluation_tab(client: NexoraClient) -> None:
    """Start runs, browse history and inspect metric cards and per-case data."""
    st.subheader("Evaluation", anchor="evaluation")
    with st.expander("Run evaluation", expanded=False):
        limited = st.checkbox("Limit cases", key="nx_eval_limited")
        limit = (
            int(st.number_input("Case limit", min_value=1, max_value=10000, value=10))
            if limited
            else None
        )
        if st.button("Run evaluation", key="nx_eval_start"):
            accepted = safe_call(
                "Start evaluation", lambda: client.run_eval(name=None, limit=limit)
            )
            if accepted and accepted.get("run_id"):
                run_id = str(accepted["run_id"])
                with st.spinner(f"Waiting for run {run_id}…"):
                    safe_call(
                        "Evaluation result",
                        lambda: client.wait_for_eval(run_id, poll_s=1.0, timeout_s=120),
                    )
                st.rerun()

    runs = safe_call("Run history", client.list_eval_runs) or []
    if not runs:
        _render_onboarding("No evaluation runs yet", "make eval")
        return

    history = pd.DataFrame(
        [
            {
                "Run": run.run_id,
                "Name": run.name or "—",
                "Dataset": run.dataset or "—",
                "Cases": run.cases,
                "Created": run.created_at,
                "Duration (ms)": run.duration_ms,
            }
            for run in runs
        ]
    )
    st.dataframe(history, hide_index=True, width="stretch")

    run_id = st.selectbox(
        "Inspect run",
        options=[run.run_id for run in runs],
        key="nx_eval_selected",
        format_func=lambda value: str(value),
    )
    detail = safe_call("Run detail", lambda run_id=run_id: client.get_eval_run(run_id))
    if detail is None:
        return

    metrics = _as_mapping(detail.get("metrics"))
    metric_columns = st.columns(len(EVAL_METRICS))
    for column, (label, keys) in zip(metric_columns, EVAL_METRICS, strict=False):
        column.metric(label, _metric_value(metrics, keys))

    st.markdown("**Per-case results**")
    frame = _case_frame(list(detail.get("per_item") or []))
    try:
        styled = frame.style.map(_case_colour, subset=["result"])
        st.dataframe(styled, hide_index=True, width="stretch")
    except (AttributeError, TypeError, ValueError):  # pragma: no cover - Styler fallback
        st.dataframe(frame, hide_index=True, width="stretch")

    st.download_button(
        "Download run JSON",
        data=json.dumps(detail, indent=2, ensure_ascii=False, default=str),
        file_name=f"eval_{run_id}.json",
        mime="application/json",
        width="stretch",
    )


def main() -> None:
    st.set_page_config(page_title="Nexora", page_icon="◈", layout="wide")
    st.markdown(f"<style>{INK_CSS}</style>", unsafe_allow_html=True)
    st.session_state["nx_api_error_shown"] = False
    _init_state()

    client = get_client()
    health = safe_call("Health", client.health)
    fetched = safe_call("Documents", client.list_documents)
    documents = fetched if fetched is not None else []
    st.session_state["nx_documents"] = documents
    if fetched is not None:
        _prune_stale_filter(documents)
    info = safe_call("System info", client.system_info) if health else None
    render_sidebar(health, documents, info)

    ask_tab, documents_tab, evaluation_tab = st.tabs(["Ask", "Documents", "Evaluation"])
    with ask_tab:
        render_ask_tab(client, documents)
    with documents_tab:
        render_documents_tab(client, documents, info)
    with evaluation_tab:
        render_evaluation_tab(client)


main()
