"""SQLite connection and schema management.

Contract: async get_db() context manager, init_db() creating documents, chunks,
queries and eval_runs tables, WAL mode, foreign keys on. Path from
settings.db_path. No ORM — parameterized SQL only.
"""
# TODO(stage-3): implement SQLite schema and connection lifecycle.
