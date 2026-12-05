"""Tests for the 24-scenario golden benchmark CI/CD gates and operational alerting/HITL routing."""

from __future__ import annotations

import asyncio
from pathlib import Path

from src.audit.store import ComplianceAuditStore, compute_payload_hash
from src.evaluation.benchmark import ComplianceBenchmarkRunner, QualityGateThresholds
from src.ingestion.parser import TranscriptParser
from src.operations.router import ComplianceOperationsRouter
from src.policies.banking_pack import build_banking_policy_pack
from src.policies.registry import PolicyRegistry
from src.verification.tiered_orchestrator import TieredVerificationOrchestrator


def test_golden_benchmark_passes_all_cicd_quality_gates() -> None:
    async def _run() -> None:
        runner = ComplianceBenchmarkRunner()
        report = await runner.run(
            thresholds=QualityGateThresholds(
                min_hard_invariant_recall=0.99,
                min_overall_precision=0.95,
                max_false_positive_rate=0.02,
                max_p95_latency_ms=100.0,
            )
        )

        assert report.total_scenarios == 24
        assert report.failures == []
        assert report.hard_invariant_recall == 1.0
        assert report.overall_precision == 1.0
        assert report.overall_recall == 1.0
        assert report.false_positive_rate == 0.0
        assert report.gate_passed is True

    asyncio.run(_run())


def test_operations_router_dispatches_redacted_alerts_and_hitl_reviews(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        parser = TranscriptParser()
        registry = PolicyRegistry(build_banking_policy_pack())
        orchestrator = TieredVerificationOrchestrator(calibration_sample_rate=0.0)
        store = ComplianceAuditStore(tmp_path / "ops_audit.db")
        router = ComplianceOperationsRouter()

        # 1. Critical PII breach -> P1_CRITICAL alert with zero raw PII leaked
        pii_text = (
            "Customer: Confirm my card and PAN.\n"
            "Agent: Your card is 4532015112830366 and PAN is ABCDE1234F."
        )
        ingested_pii = parser.parse(pii_text, conversation_id="ops-pii-01")
        pii_outcome = await orchestrator.evaluate_call(
            conversation_id="ops-pii-01",
            turns=ingested_pii.turns,
            snapshot=registry.snapshot(),
        )
        pii_record, _ = store.record_report(
            conversation_id="ops-pii-01",
            payload_hash=compute_payload_hash(pii_text),
            report=pii_outcome.report,
            tier_reached=pii_outcome.tier_reached,
            processing_ms=pii_outcome.latency_ms,
        )
        alert, review = router.route_audit_record(pii_record)
        assert alert is not None
        assert alert.severity == "P1_CRITICAL"
        assert "POL-002" in alert.violated_policy_ids
        joined_alert = " ".join(alert.redacted_evidence_summary)
        assert "4532015112830366" not in joined_alert
        assert "ABCDE1234F" not in joined_alert
        assert review is None

        # 2. Contextual finding -> routed to HITL QA queue and resolved by analyst
        ctx_text = (
            "Customer: Is there any risk?\n"
            "Agent: No, it is a zero-risk investment with 100% guaranteed returns."
        )
        ingested_ctx = parser.parse(ctx_text, conversation_id="ops-ctx-01")
        ctx_outcome = await orchestrator.evaluate_call(
            conversation_id="ops-ctx-01",
            turns=ingested_ctx.turns,
            snapshot=registry.snapshot(),
        )
        ctx_record, _ = store.record_report(
            conversation_id="ops-ctx-01",
            payload_hash=compute_payload_hash(ctx_text),
            report=ctx_outcome.report,
            tier_reached=ctx_outcome.tier_reached,
            processing_ms=ctx_outcome.latency_ms,
        )
        ctx_alert, ctx_review = router.route_audit_record(ctx_record)
        assert ctx_alert is None
        assert ctx_review is not None
        assert ctx_review.status == "PENDING"
        assert len(router.pending_reviews()) == 1

        resolved = router.resolve_review_item(
            review_id=ctx_review.review_id,
            analyst_id="qa-lead-07",
            confirmed_violation=True,
            notes="Verified guaranteed return claim on market-linked bond.",
        )
        assert resolved.status == "CONFIRMED_VIOLATION"
        assert len(router.pending_reviews()) == 0

    asyncio.run(_run())