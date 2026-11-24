"""Compile and expose the LangGraph StateGraph.

Contract: build_workflow() -> CompiledGraph; conditional edges implement the
retrieval/rewrite and validation/repair loops with max_graph_retrieval_loops.
Streaming and trace_id propagation via core.logging request_id contextvar.
"""
# TODO(stage-6): compile the graph with conditional edges and loop guards.
