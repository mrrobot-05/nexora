"""Prompt-injection detection for untrusted document text.

Contract: scan(text) -> Finding list; wrap retrieved passages with explicit
"untrusted data" delimiters; strip or neutralize imperative instructions that
attempt to override system policy. Failure mode is fail-closed (abstain).
"""
# TODO(stage-6): implement injection scanning and delimiters.
