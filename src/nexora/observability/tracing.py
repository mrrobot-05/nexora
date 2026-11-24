"""Trace lifecycle helpers.

Contract: start_trace() -> trace_id, attach it to the logging request_id
contextvar, and record span events to SQLite. trace_id is returned in every
AnswerPayload and QueryResponse.
"""
# TODO(stage-7): implement trace creation and span recording.
