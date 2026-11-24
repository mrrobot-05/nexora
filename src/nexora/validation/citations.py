"""Citation parsing and quote verification.

Contract: parse_citations(text) -> list[Citation]; verify_quote(quote, chunks)
-> bool using exact match then normalized fuzzy match; unsupported-claim
heuristic flags sentences with no overlapping cited chunk. Drives abstention.
"""
# TODO(stage-6): implement citation parsing, exact/fuzzy quote checks and claim heuristics.
