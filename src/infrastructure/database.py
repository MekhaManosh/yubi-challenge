"""Thread-safe SQLite connection manager with WAL concurrency and atomic BEGIN IMMEDIATE writes."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS policy_snapshots (
        snapshot_hash TEXT PRIMARY KEY,
        policy_pack_version TEXT NOT NULL,
        created_at TEXT NOT NULL,
        policies_json TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_evaluations (
        evaluation_id TEXT PRIMARY KEY,
        conversation_id TEXT NOT NULL,
        idempotency_key TEXT NOT NULL UNIQUE,
        agent_id TEXT NOT NULL,
        customer_pseudonym_hash TEXT NOT NULL,
        evaluated_at TEXT NOT NULL,
        policy_pack_version TEXT NOT NULL,
        policy_snapshot_hash TEXT NOT NULL,
        evaluator_version TEXT NOT NULL,
        status TEXT NOT NULL,
        highest_severity TEXT NOT NULL,
        risk_score REAL NOT NULL,
        findings_count INTEGER NOT NULL,
        hard_violation_count INTEGER NOT NULL,
        findings_json TEXT NOT NULL,
        processing_duration_ms REAL NOT NULL,
        content_fingerprint TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        FOREIGN KEY (policy_snapshot_hash) REFERENCES policy_snapshots(snapshot_hash)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_audit_conv_id ON audit_evaluations(conversation_id);",
    "CREATE INDEX IF NOT EXISTS idx_audit_agent_id ON audit_evaluations(agent_id);",
    "CREATE INDEX IF NOT EXISTS idx_audit_status ON audit_evaluations(status);",
    "CREATE INDEX IF NOT EXISTS idx_audit_evaluated_at ON audit_evaluations(evaluated_at);",
)


class SQLiteDatabaseManager:
    """Manages SQLite connections with connection-level PRAGMAs outside DDL transactions."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._memory_conn: sqlite3.Connection | None = (
            self._create_connection() if db_path == ":memory:" else None
        )
        self.initialize_schema()

    def _create_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.db_path,
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._memory_conn if self._memory_conn is not None else self._create_connection()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                if self._memory_conn is None:
                    conn.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._memory_conn if self._memory_conn is not None else self._create_connection()
            try:
                yield conn
            finally:
                if self._memory_conn is None:
                    conn.close()

    def initialize_schema(self) -> None:
        with self.transaction() as conn:
            for stmt in DDL_STATEMENTS:
                conn.execute(stmt.strip())