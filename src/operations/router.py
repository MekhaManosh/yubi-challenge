"""Operational breach alerting and Human-in-the-Loop (HITL) QA review queue."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.audit.store import AuditRecord
from src.policies.models import EnforcementMode, Severity


class IncidentAlert(BaseModel):
    """High-priority security/compliance alert dispatched for HARD_INVARIANT breaches."""

    model_config = ConfigDict(frozen=True)

    alert_id: str
    audit_id: int
    conversation_id: str
    severity: Literal["P1_CRITICAL", "P2_HIGH"]
    violated_policy_ids: list[str]
    redacted_evidence_summary: list[str]
    created_at_utc: str


class HITLReviewItem(BaseModel):
    """Contextual or degraded evaluation queued for human compliance analyst review."""

    model_config = ConfigDict(frozen=True)

    review_id: str
    audit_id: int
    conversation_id: str
    reason: Literal["CONTEXTUAL_FINDING", "DEGRADED_FALLBACK"]
    candidate_policy_ids: list[str]
    redacted_evidence_summary: list[str]
    status: Literal["PENDING", "CONFIRMED_VIOLATION", "FALSE_POSITIVE_OVERRIDDEN"] = "PENDING"
    analyst_id: str | None = None
    analyst_notes: str | None = None
    resolved_at_utc: str | None = None


class ComplianceOperationsRouter:
    """Routes persisted AuditRecords into real-time breach alerts and HITL QA queues."""

    def __init__(self) -> None:
        self._alerts: list[IncidentAlert] = []
        self._review_queue: dict[str, HITLReviewItem] = {}

    def route_audit_record(self, record: AuditRecord) -> tuple[IncidentAlert | None, HITLReviewItem | None]:
        """Inspect an AuditRecord and emit incident alerts and/or HITL review tasks."""
        alert: IncidentAlert | None = None
        review_item: HITLReviewItem | None = None
        now_utc = datetime.now(timezone.utc).isoformat()

        hard_findings = [
            f for f in record.findings if f.enforcement_mode == EnforcementMode.HARD_INVARIANT
        ]
        contextual_findings = [
            f
            for f in record.findings
            if f.enforcement_mode in {EnforcementMode.CONTEXTUAL, EnforcementMode.INFORMATIONAL}
        ]

        # 1. Immediate P1/P2 alert for HARD_INVARIANT breaches (with redacted evidence only)
        if hard_findings:
            has_critical = any(f.severity == Severity.CRITICAL for f in hard_findings)
            redacted_quotes = [
                quote for f in hard_findings for quote in f.evidence_quotes
            ]
            alert = IncidentAlert(
                alert_id=f"ALT-{record.audit_id}",
                audit_id=record.audit_id,
                conversation_id=record.conversation_id,
                severity="P1_CRITICAL" if has_critical else "P2_HIGH",
                violated_policy_ids=sorted({f.policy_id for f in hard_findings}),
                redacted_evidence_summary=redacted_quotes,
                created_at_utc=now_utc,
            )
            self._alerts.append(alert)

        # 2. Queue contextual findings or degraded evaluations for human analyst QA
        if contextual_findings or record.degraded:
            reason: Literal["CONTEXTUAL_FINDING", "DEGRADED_FALLBACK"] = (
                "DEGRADED_FALLBACK" if record.degraded else "CONTEXTUAL_FINDING"
            )
            redacted_ctx = [
                quote for f in contextual_findings for quote in f.evidence_quotes
            ]
            review_id = f"HITL-{record.audit_id}"
            review_item = HITLReviewItem(
                review_id=review_id,
                audit_id=record.audit_id,
                conversation_id=record.conversation_id,
                reason=reason,
                candidate_policy_ids=sorted({f.policy_id for f in contextual_findings}),
                redacted_evidence_summary=redacted_ctx,
            )
            self._review_queue[review_id] = review_item

        return alert, review_item

    def resolve_review_item(
        self,
        *,
        review_id: str,
        analyst_id: str,
        confirmed_violation: bool,
        notes: str = "",
    ) -> HITLReviewItem:
        """Record a human QA analyst decision on a queued contextual finding."""
        existing = self._review_queue.get(review_id)
        if existing is None:
            raise KeyError(f"Unknown review_id: {review_id}")

        updated = existing.model_copy(
            update={
                "status": (
                    "CONFIRMED_VIOLATION"
                    if confirmed_violation
                    else "FALSE_POSITIVE_OVERRIDDEN"
                ),
                "analyst_id": analyst_id,
                "analyst_notes": notes,
                "resolved_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        self._review_queue[review_id] = updated
        return updated

    @property
    def alerts(self) -> list[IncidentAlert]:
        return list(self._alerts)

    def pending_reviews(self) -> list[HITLReviewItem]:
        return [item for item in self._review_queue.values() if item.status == "PENDING"]