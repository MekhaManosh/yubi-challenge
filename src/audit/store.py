"""Append-only WAL-mode SQLite audit log and idempotency store for high-throughput compliance."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.verification.models import PolicyFinding, VerificationReport


class AuditRecord(BaseModel):
    """Immutable persisted compliance audit entry."""

    model_config = ConfigDict(frozen=True)

    audit_id: int
    conversation_id: str
    payload_hash: str
    pack_id: str
    pack_version: str
    policy_snapshot_hash: str
    tier_reached: str
    hard_invariant_violations: int
    contextual_violations: int
    informational_violations: int
    findings: list[PolicyFinding] = Field(default_factory=list)
    degraded: bool = False
    processing_ms: float = 0.0
    created_at_utc: str


class AuditMetricsSnapshot(BaseModel):
    """Operational telemetry aggregated across persisted audit records."""

    model_config = ConfigDict(frozen=True)

    total_audited_calls: int
    calls_with_hard_violations: int
    calls_with_contextual_violations: int
    tier_3_escalated_calls: int
    degraded_evaluations: int
    avg_processing_ms: float


def compute_payload_hash(canonical_payload: str) -> str:
    """Return a deterministic SHA-256 fingerprint for idempotent deduplication."""
    return hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()


class ComplianceAuditStore:
    """Thread-safe, WAL-mode SQLite persistence layer for compliance verification reports."""

    def __init__(self, db_path: str | Path = "audit_ledger.db") -> None:
        self._db_path = str(db_path)
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _initialize_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS compliance_audit_log (
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    pack_id TEXT NOT NULL,
                    pack_version TEXT NOT NULL,
                    policy_snapshot_hash TEXT NOT NULL,
                    tier_reached TEXT NOT NULL,
                    hard_invariant_violations INTEGER NOT NULL,
                    contextual_violations INTEGER NOT NULL,
                    informational_violations INTEGER NOT NULL,
                    findings_json TEXT NOT NULL,
                    telemetry_json TEXT NOT NULL,
                    degraded INTEGER NOT NULL,
                    processing_ms REAL NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    UNIQUE(conversation_id, payload_hash)
                );

                CREATE INDEX IF NOT EXISTS idx_audit_conv_id
                    ON compliance_audit_log(conversation_id);

                CREATE INDEX IF NOT EXISTS idx_audit_hard_violations
                    ON compliance_audit_log(hard_invariant_violations);
                """
            )
            conn.commit()
        finally:
            conn.close()

    def find_existing(self, conversation_id: str, payload_hash: str) -> AuditRecord | None:
        """Return an existing AuditRecord if this exact conversation payload was already processed."""
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT * FROM compliance_audit_log
                WHERE conversation_id = ? AND payload_hash = ?
                """,
                (conversation_id, payload_hash),
            ).fetchone()
            return self._row_to_record(row) if row is not None else None
        finally:
            conn.close()

    def record_report(
        self,
        *,
        conversation_id: str,
        payload_hash: str,
        report: VerificationReport,
        tier_reached: str,
        processing_ms: float,
    ) -> tuple[AuditRecord, bool]:
        """Persist a VerificationReport idempotently.

        Returns `(record, created)` where `created` is `False` if a duplicate
        `(conversation_id, payload_hash)` already existed.
        """
        existing = self.find_existing(conversation_id, payload_hash)
        if existing is not None:
            return existing, False

        findings_payload = json.dumps([f.model_dump(mode="json") for f in report.findings])
        telemetry_payload = report.semantic_telemetry.model_dump_json()
        created_at = datetime.now(timezone.utc).isoformat()

        conn = self._connect()
        try:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO compliance_audit_log (
                    conversation_id,
                    payload_hash,
                    pack_id,
                    pack_version,
                    policy_snapshot_hash,
                    tier_reached,
                    hard_invariant_violations,
                    contextual_violations,
                    informational_violations,
                    findings_json,
                    telemetry_json,
                    degraded,
                    processing_ms,
                    created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    payload_hash,
                    report.pack_id,
                    report.pack_version,
                    report.policy_snapshot_hash,
                    tier_reached,
                    report.hard_invariant_violations,
                    report.contextual_violations,
                    report.informational_violations,
                    findings_payload,
                    telemetry_payload,
                    1 if report.semantic_telemetry.degraded else 0,
                    round(processing_ms, 3),
                    created_at,
                ),
            )
            conn.commit()
            was_inserted = cursor.rowcount > 0
        finally:
            conn.close()

        stored = self.find_existing(conversation_id, payload_hash)
        assert stored is not None
        return stored, was_inserted

    def list_critical_breaches(self, limit: int = 50) -> list[AuditRecord]:
        """Fetch recent calls containing one or more HARD_INVARIANT violations."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM compliance_audit_log
                WHERE hard_invariant_violations > 0
                ORDER BY audit_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [self._row_to_record(r) for r in rows]
        finally:
            conn.close()

    def get_metrics(self) -> AuditMetricsSnapshot:
        """Compute aggregate throughput, escalation, and breach metrics."""
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_calls,
                    COALESCE(SUM(CASE WHEN hard_invariant_violations > 0 THEN 1 ELSE 0 END), 0) AS hard_calls,
                    COALESCE(SUM(CASE WHEN contextual_violations > 0 THEN 1 ELSE 0 END), 0) AS ctx_calls,
                    COALESCE(SUM(CASE WHEN tier_reached = 'TIER_3_DEEP_LLM' THEN 1 ELSE 0 END), 0) AS tier3_calls,
                    COALESCE(SUM(degraded), 0) AS degraded_calls,
                    COALESCE(AVG(processing_ms), 0.0) AS avg_ms
                FROM compliance_audit_log
                """
            ).fetchone()
            return AuditMetricsSnapshot(
                total_audited_calls=int(row["total_calls"]),
                calls_with_hard_violations=int(row["hard_calls"]),
                calls_with_contextual_violations=int(row["ctx_calls"]),
                tier_3_escalated_calls=int(row["tier3_calls"]),
                degraded_evaluations=int(row["degraded_calls"]),
                avg_processing_ms=round(float(row["avg_ms"]), 3),
            )
        finally:
            conn.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> AuditRecord:
        raw_findings: list[dict[str, Any]] = json.loads(row["findings_json"])
        findings = [PolicyFinding.model_validate(item) for item in raw_findings]
        return AuditRecord(
            audit_id=int(row["audit_id"]),
            conversation_id=str(row["conversation_id"]),
            payload_hash=str(row["payload_hash"]),
            pack_id=str(row["pack_id"]),
            pack_version=str(row["pack_version"]),
            policy_snapshot_hash=str(row["policy_snapshot_hash"]),
            tier_reached=str(row["tier_reached"]),
            hard_invariant_violations=int(row["hard_invariant_violations"]),
            contextual_violations=int(row["contextual_violations"]),
            informational_violations=int(row["informational_violations"]),
            findings=findings,
            degraded=bool(row["degraded"]),
            processing_ms=float(row["processing_ms"]),
            created_at_utc=str(row["created_at_utc"]),
        )