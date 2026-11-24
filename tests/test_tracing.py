"""Tests for span recording, trace persistence and node instrumentation."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from nexora.core.logging import get_request_id
from nexora.observability.tracing import (
    TraceRecorder,
    TraceStore,
    get_active_recorder,
    request_context,
    reset_active_recorder,
    set_active_recorder,
    timed_node,
)


def test_span_durations_are_non_negative() -> None:
    recorder = TraceRecorder("trace-1")
    with recorder.span("retrieve", k="v"):
        pass
    span = recorder.spans[0]
    assert span.duration_ms >= 0
    assert span.status == "ok" and span.attributes == {"k": "v"}
    assert span.ended_at >= span.started_at


def test_nested_spans_are_recorded_with_parent() -> None:
    recorder = TraceRecorder("trace-2")
    with recorder.span("outer"), recorder.span("inner"):
        pass
    spans = {span.name: span for span in recorder.spans}
    assert set(spans) == {"outer", "inner"}
    assert spans["inner"].attributes["parent"] == "outer"


def test_error_span_records_exception_and_reraises() -> None:
    recorder = TraceRecorder("trace-3")
    with pytest.raises(ValueError, match="boom"), recorder.span("failing", stage="test"):
        raise ValueError("boom")
    span = recorder.spans[0]
    assert span.status == "error"
    assert "boom" in (span.error or "")


def test_async_span_context_manager() -> None:
    recorder = TraceRecorder("trace-async")

    async def workload() -> None:
        async with recorder.span("async-node"):
            await asyncio.sleep(0)

    asyncio.run(workload())
    assert [span.name for span in recorder.spans] == ["async-node"]


def test_disabled_recorder_does_not_store_spans() -> None:
    recorder = TraceRecorder("trace-off", enabled=False)
    with recorder.span("ignored"):
        pass
    recorder.record("also-ignored")
    assert recorder.spans == []


def test_summary_reports_total_and_slowest_three() -> None:
    recorder = TraceRecorder("trace-4")
    for index, duration in enumerate([5.0, 20.0, 3.0, 11.0]):
        recorder.record(f"node-{index}", duration_ms=duration)
    summary = recorder.summary()
    assert summary["trace_id"] == "trace-4"
    assert summary["total_ms"] == pytest.approx(39.0)
    assert [item["name"] for item in summary["slowest"]] == [
        "node-1", "node-3", "node-0"
    ]


@pytest.mark.asyncio
async def test_timed_node_adds_metrics_without_mutating_state() -> None:
    state = {"trace_id": "trace-node", "metrics": {"existing": 1.5}}

    @timed_node("my_node")
    async def node(state: dict) -> dict:
        return {"draft_answer": "ok"}

    result = await node(state)
    assert result["draft_answer"] == "ok"
    assert "my_node" in result["metrics"]
    assert result["metrics"]["existing"] == 1.5
    assert state["metrics"] == {"existing": 1.5}


@pytest.mark.asyncio
async def test_timed_node_records_error_and_reraises() -> None:
    recorder = TraceRecorder("trace-error-node")
    token = set_active_recorder(recorder)
    try:

        @timed_node("bad_node")
        async def node(state: dict) -> dict:
            raise RuntimeError("node failed")

        with pytest.raises(RuntimeError, match="node failed"):
            await node({"trace_id": "trace-error-node"})
        assert recorder.spans[-1].status == "error"
        assert "node failed" in (recorder.spans[-1].error or "")
    finally:
        reset_active_recorder(token)


def test_trace_store_writes_parseable_json(tmp_path) -> None:
    settings = SimpleNamespace(trace_dir=tmp_path / "traces")
    store = TraceStore(settings)
    recorder = TraceRecorder("trace-save")
    with recorder.span("one"):
        pass
    assert store.save(recorder)
    path = settings.trace_dir / "trace-save.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["trace_id"] == "trace-save"
    assert data["span_count"] == 1
    assert store.get("trace-save")["trace_id"] == "trace-save"


def test_trace_store_ring_is_bounded(tmp_path) -> None:
    store = TraceStore(SimpleNamespace(trace_dir=tmp_path / "traces"))
    for index in range(105):
        store.save(TraceRecorder(f"trace-{index}"))
    assert len(store.list_recent(200)) <= 100
    assert len(store.list_recent(3)) == 3
    assert store.list_recent(1)[0]["trace_id"] == "trace-104"


def test_trace_store_disk_failure_does_not_raise(tmp_path) -> None:
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("I am a file", encoding="utf-8")
    store = TraceStore(SimpleNamespace(trace_dir=blocked))
    assert store.save(TraceRecorder("trace-fail")) is False


def test_trace_store_handles_broken_settings_property() -> None:
    class BrokenSettings:
        @property
        def trace_dir(self):
            raise OSError("cannot create dir")

    store = TraceStore(BrokenSettings())
    assert store.save(TraceRecorder("trace-broken")) is False


def test_trace_store_prune_removes_old_files(tmp_path) -> None:
    import os
    import time

    directory = tmp_path / "traces"
    store = TraceStore(SimpleNamespace(trace_dir=directory))
    store.save(TraceRecorder("old"))
    path = directory / "old.json"
    old_time = time.time() - 48 * 3600
    os.utime(path, (old_time, old_time))
    assert store.prune(older_than_hours=24) == 1
    assert not path.exists()


def test_request_context_binds_logging_request_id() -> None:
    previous = get_request_id()
    with request_context("trace-context") as trace_id:
        assert trace_id == "trace-context"
        assert get_request_id() == "trace-context"
        assert get_active_recorder().trace_id == "trace-context"
    assert get_request_id() == previous
