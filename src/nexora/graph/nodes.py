"""LangGraph node functions.

Nodes in order: parse_query -> retrieve -> grade -> (rewrite -> retrieve loop)
-> build_context -> generate -> validate_citations -> (repair loop) -> abstain
or finalize. Each node is async, takes GraphState, returns a partial state dict.
"""
# TODO(stage-6): implement workflow nodes with bounded retries.
