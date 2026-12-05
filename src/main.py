"""FastAPI application wiring real-time voice gates, 3-tier audit pipeline, and ops endpoints."""

from __future__ import annotations

import hashlib
import json
import tempfile
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.audit.store import ComplianceAuditStore, compute_payload_hash
from src.evaluation.benchmark import ComplianceBenchmarkRunner, QualityGateThresholds
from src.ingestion.models import SpeakerRole, TranscriptTurn
from src.ingestion.parser import TranscriptIngestionError, TranscriptParser
from src.operations.router import ComplianceOperationsRouter
from src.pipeline.worker_pool import AsyncAuditWorkerPool, CallAuditJob
from src.policies.banking_pack import build_banking_policy_pack
from src.policies.registry import PolicyRegistry
from src.verification.deterministic import DeterministicInvariantEngine
from src.verification.semantic import LocalContextualSemanticEvaluator, SemanticEvaluator
from src.verification.tiered_orchestrator import TieredVerificationOrchestrator
from src.verification.voice_guard import InlinePreActionGate, ToolCallEvent


def _get_snapshot_hash(registry: PolicyRegistry, snapshot: Any) -> str:
    """Resolve or deterministically compute the active policy pack snapshot hash."""
    if hasattr(snapshot, "policy_snapshot_hash"):
        return str(snapshot.policy_snapshot_hash)
    if hasattr(registry, "snapshot_hash") and callable(registry.snapshot_hash):
        return str(registry.snapshot_hash())
    return hashlib.sha256(snapshot.model_dump_json().encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------


class VerifyTranscriptRequest(BaseModel):
    """Single-call verification request supporting raw text or structured turns + tool calls."""

    conversation_id: str | None = Field(default=None, max_length=128)
    transcript_text: str | None = None
    turns: list[dict[str, Any]] | None = None
    tool_calls: list[ToolCallEvent] = Field(default_factory=list)
    force_deep_audit: bool = False


class PolicyToggleRequest(BaseModel):
    """Request payload for enabling or disabling a compliance policy dynamically."""

    enabled: bool


class TurnPayload(BaseModel):
    """Single conversation turn passed to real-time inline voice gates."""

    turn_index: int = Field(..., ge=0)
    speaker: SpeakerRole
    text: str = Field(..., min_length=1)


class UtteranceGateRequest(BaseModel):
    """Pre-TTS inline check request for a candidate agent utterance."""

    prior_turns: list[TurnPayload] = Field(default_factory=list)
    candidate_agent_text: str = Field(..., min_length=1)


class ToolGateRequest(BaseModel):
    """Pre-API inline check request before an autonomous voice agent executes a tool."""

    prior_turns: list[TurnPayload] = Field(default_factory=list)
    pending_tool: ToolCallEvent


class BatchAuditRequest(BaseModel):
    """High-throughput batch ingestion payload for post-call auditing."""

    jobs: list[CallAuditJob] = Field(..., min_length=1, max_length=5000)


class HITLResolutionRequest(BaseModel):
    """Human QA analyst resolution payload for a queued contextual finding."""

    analyst_id: str = Field(..., min_length=1, max_length=64)
    confirmed_violation: bool
    notes: str = Field(default="", max_length=1024)


# ---------------------------------------------------------------------------
# Application Factory
# ---------------------------------------------------------------------------


def create_app(
    *,
    audit_db_path: str | Path | None = None,
    deep_semantic_evaluator: SemanticEvaluator | None = None,
    calibration_sample_rate: float = 0.05,
    num_workers: int = 4,
) -> FastAPI:
    """Create and configure the AI Voice Agent Safety & Invariant Verification API."""
    if audit_db_path is None:
        tmp_dir = tempfile.mkdtemp(prefix="yubi_compliance_audit_")
        resolved_db_path: str | Path = Path(tmp_dir) / "audit_ledger.db"
    else:
        resolved_db_path = audit_db_path

    registry = PolicyRegistry(build_banking_policy_pack())
    parser = TranscriptParser()
    audit_store = ComplianceAuditStore(resolved_db_path)
    operations_router = ComplianceOperationsRouter()
    inline_gate = InlinePreActionGate()

    orchestrator = TieredVerificationOrchestrator(
        deterministic_engine=DeterministicInvariantEngine(),
        local_semantic_evaluator=LocalContextualSemanticEvaluator(),
        deep_semantic_evaluator=deep_semantic_evaluator,
        calibration_sample_rate=calibration_sample_rate,
    )
    worker_pool = AsyncAuditWorkerPool(
        registry=registry,
        orchestrator=orchestrator,
        audit_store=audit_store,
        parser=parser,
        num_workers=num_workers,
    )
    benchmark_runner = ComplianceBenchmarkRunner(
        orchestrator=orchestrator,
        registry=registry,
        parser=parser,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await worker_pool.start()
        try:
            yield
        finally:
            await worker_pool.drain_and_stop()

    app = FastAPI(
        title="AI Voice Agent Safety & Invariant Verification Platform",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.state.registry = registry
    app.state.audit_store = audit_store
    app.state.operations_router = operations_router
    app.state.worker_pool = worker_pool
    app.state.inline_gate = inline_gate

    # -----------------------------------------------------------------------
    # 1. Health & Policy Governance Endpoints
    # -----------------------------------------------------------------------

    @app.get("/health")
    def health() -> dict[str, Any]:
        snapshot = registry.snapshot()
        enabled_count = sum(1 for p in snapshot.policies if p.enabled)
        return {
            "status": "ok",
            "pack_id": snapshot.pack_id,
            "pack_version": snapshot.pack_version,
            "policy_snapshot_hash": _get_snapshot_hash(registry, snapshot),
            "total_policies": len(snapshot.policies),
            "enabled_policies": enabled_count,
        }

    @app.patch("/policies/{policy_id}")
    def toggle_policy(policy_id: str, body: PolicyToggleRequest) -> dict[str, Any]:
        try:
            if hasattr(registry, "set_policy_enabled"):
                updated = registry.set_policy_enabled(policy_id, body.enabled)
            elif hasattr(registry, "set_enabled"):
                updated = registry.set_enabled(policy_id, body.enabled)
            elif hasattr(registry, "update_policy"):
                updated = registry.update_policy(policy_id, enabled=body.enabled)
            else:
                raise HTTPException(
                    status_code=500,
                    detail="PolicyRegistry does not expose a policy toggle method.",
                )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        snapshot = registry.snapshot()
        snap_hash = _get_snapshot_hash(registry, snapshot)
        if isinstance(updated, BaseModel):
            payload = updated.model_dump(mode="json")
            payload["pack_version"] = snapshot.pack_version
            payload["policy_snapshot_hash"] = snap_hash
            return payload

        return {
            "policy_id": policy_id,
            "enabled": body.enabled,
            "pack_version": snapshot.pack_version,
            "policy_snapshot_hash": snap_hash,
        }

    # -----------------------------------------------------------------------
    # 2. Synchronous & Batch Compliance Verification Endpoints
    # -----------------------------------------------------------------------

    @app.post("/verify")
    async def verify_transcript(body: VerifyTranscriptRequest) -> Any:
        conv_id = body.conversation_id or f"conv-{uuid.uuid4().hex[:12]}"
        try:
            if body.turns is not None:
                ingested = parser.parse(body.turns, conversation_id=conv_id)
            elif body.transcript_text is not None:
                ingested = parser.parse(body.transcript_text, conversation_id=conv_id)
            else:
                raise TranscriptIngestionError(
                    "Either 'transcript_text' or 'turns' must be provided."
                )
        except TranscriptIngestionError as exc:
            return JSONResponse(status_code=422, content={"detail": str(exc)})

        snapshot = registry.snapshot()
        snap_hash = _get_snapshot_hash(registry, snapshot)
        outcome = await orchestrator.evaluate_call(
            conversation_id=conv_id,
            turns=ingested.turns,
            snapshot=snapshot,
            tool_calls=body.tool_calls,
            force_deep_audit=body.force_deep_audit,
        )

        canonical_payload = json.dumps(
            {
                "transcript_text": body.transcript_text,
                "turns": body.turns,
                "tool_calls": [tc.model_dump(mode="json") for tc in body.tool_calls],
                "policy_snapshot_hash": snap_hash,
            },
            sort_keys=True,
        )
        record, created = audit_store.record_report(
            conversation_id=conv_id,
            payload_hash=compute_payload_hash(canonical_payload),
            report=outcome.report,
            tier_reached=outcome.tier_reached,
            processing_ms=outcome.latency_ms,
        )

        alert = None
        review = None
        if created:
            alert, review = operations_router.route_audit_record(record)

        ingestion_payload = {
            "conversation_id": conv_id,
            **ingested.model_dump(mode="json"),
        }

        return {
            "ingestion": ingestion_payload,
            "report": outcome.report.model_dump(mode="json"),
            "tier_reached": outcome.tier_reached,
            "escalation_reasons": outcome.escalation_reasons,
            "audit_id": record.audit_id,
            "alert_dispatched": alert.alert_id if alert is not None else None,
            "hitl_review_id": review.review_id if review is not None else None,
        }

    @app.post("/audit/batch")
    async def audit_batch(body: BatchAuditRequest) -> dict[str, Any]:
        await worker_pool.start()
        for job in body.jobs:
            await worker_pool.submit(job)
        await worker_pool.drain_and_stop()

        for job in body.jobs:
            rec = worker_pool.get_result(job.conversation_id)
            if rec is not None:
                operations_router.route_audit_record(rec)

        return {
            "submitted": len(body.jobs),
            "processed": worker_pool.stats.processed,
            "deduplicated_skips": worker_pool.stats.deduplicated_skips,
            "failed_to_dlq": worker_pool.stats.failed_to_dlq,
            "dead_letters": [dl.model_dump(mode="json") for dl in worker_pool.stats.dead_letters],
        }

    # -----------------------------------------------------------------------
    # 3. Low-Latency (< 50 ms) Inline Pre-TTS & Pre-Tool-Call Guardrails
    # -----------------------------------------------------------------------

    @app.post("/gate/utterance")
    def gate_utterance(body: UtteranceGateRequest) -> dict[str, Any]:
        turns = [
            TranscriptTurn(
                turn_index=t.turn_index,
                speaker=t.speaker,
                text=t.text,
            )
            for t in body.prior_turns
        ]
        decision = inline_gate.check_utterance(turns, body.candidate_agent_text)
        return decision.model_dump(mode="json")

    @app.post("/gate/tool")
    def gate_tool(body: ToolGateRequest) -> dict[str, Any]:
        turns = [
            TranscriptTurn(
                turn_index=t.turn_index,
                speaker=t.speaker,
                text=t.text,
            )
            for t in body.prior_turns
        ]
        decision = inline_gate.check_tool_call(turns, body.pending_tool)
        return decision.model_dump(mode="json")

    # -----------------------------------------------------------------------
    # 4. Audit Ledger, Metrics, Operations & Golden Benchmark Endpoints
    # -----------------------------------------------------------------------

    @app.get("/audit/breaches")
    def list_breaches(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        records = audit_store.list_critical_breaches(limit=limit)
        return {
            "count": len(records),
            "breaches": [r.model_dump(mode="json") for r in records],
        }

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        audit_metrics = audit_store.get_metrics()
        return {
            "audit": audit_metrics.model_dump(mode="json"),
            "worker_pool": {
                "enqueued": worker_pool.stats.enqueued,
                "processed": worker_pool.stats.processed,
                "deduplicated_skips": worker_pool.stats.deduplicated_skips,
                "failed_to_dlq": worker_pool.stats.failed_to_dlq,
            },
            "operations": {
                "total_alerts": len(operations_router.alerts),
                "pending_hitl_reviews": len(operations_router.pending_reviews()),
            },
        }

    @app.get("/operations/alerts")
    def get_alerts() -> dict[str, Any]:
        return {
            "count": len(operations_router.alerts),
            "alerts": [a.model_dump(mode="json") for a in operations_router.alerts],
        }

    @app.get("/operations/hitl")
    def get_pending_hitl() -> dict[str, Any]:
        pending = operations_router.pending_reviews()
        return {
            "count": len(pending),
            "reviews": [r.model_dump(mode="json") for r in pending],
        }

    @app.post("/operations/hitl/{review_id}/resolve")
    def resolve_hitl(review_id: str, body: HITLResolutionRequest) -> dict[str, Any]:
        try:
            resolved = operations_router.resolve_review_item(
                review_id=review_id,
                analyst_id=body.analyst_id,
                confirmed_violation=body.confirmed_violation,
                notes=body.notes,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return resolved.model_dump(mode="json")

    @app.post("/benchmark/run")
    async def run_benchmark() -> dict[str, Any]:
        report = await benchmark_runner.run(thresholds=QualityGateThresholds())
        return report.model_dump(mode="json")

    return app


app = create_app()