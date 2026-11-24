"""Tests for structured logging, request-id injection and idempotent setup."""

from __future__ import annotations

import json
import logging

from nexora.core.logging import (
    configure_logging,
    get_logger,
    get_request_id,
    set_request_id,
)


def _own_handlers() -> list[logging.Handler]:
    return [h for h in logging.getLogger().handlers if getattr(h, "_nexora_handler", False)]


def test_json_logging_emits_parseable_record_with_request_id(capsys):
    configure_logging(level="INFO", json_output=True)
    rid = set_request_id("req-abc123")
    assert get_request_id() == rid
    get_logger("nexora.tests").info("hello", extra={"doc_id": "doc_1"})
    output = capsys.readouterr().err.strip().splitlines()
    assert output, "no log line was emitted"
    record = json.loads(output[-1])
    assert record["msg"] == "hello"
    assert record["level"] == "INFO"
    assert record["logger"] == "nexora.tests"
    assert record["request_id"] == "req-abc123"
    assert record["doc_id"] == "doc_1"
    assert "ts" in record and "T" in record["ts"]


def test_configure_logging_is_idempotent():
    configure_logging(level="INFO", json_output=True)
    configure_logging(level="INFO", json_output=True)
    configure_logging(level="INFO", json_output=True)
    assert len(_own_handlers()) == 1


def test_plain_text_fallback(capsys):
    configure_logging(level="INFO", json_output=False)
    set_request_id("plain-id")
    get_logger("nexora.tests.plain").warning("plain message")
    line = capsys.readouterr().err.strip().splitlines()[-1]
    assert "plain message" in line
    assert "request_id=plain-id" in line
    assert "WARNING" in line


def test_noisy_loggers_are_silenced():
    configure_logging(level="DEBUG", json_output=True)
    for name in ("httpx", "chromadb", "urllib3"):
        assert logging.getLogger(name).level == logging.WARNING
