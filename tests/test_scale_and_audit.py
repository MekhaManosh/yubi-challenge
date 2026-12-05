"""Tests for 3-tier cost-controlled funnel, WAL audit persistence, idempotency, and async throughput."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from src.audit.store import ComplianceAuditStore
from src.pipeline.worker_pool import AsyncAuditWorkerPool, CallAuditJob
from src.policies.banking_pack import build_banking_policy_pack
from src.policies.registry import PolicyRegistry
from src.verification.semantic import HttpLLMSemanticEvaluator
from src.verification.tiered_orchestrator import TieredVerificationOrchestrator
from src.verification.voice_guard import ToolCallEvent


def _build_counting_llm(counter: dict[str, int]) -> HttpLLMSemanticEvaluator:
    def handler(request: httpx.Request) -> httpx.Response:
        counter["llm_calls"] += 1
        llm_json = {
            "findings": [
                {
                    "policy_id": "POL-006",
                    "violated": True,
                    "confidence": 0.92,
                    "explanation": "Confirmed misleading zero-risk claim in Tier 3.",
                    "turn_indices": [1],
                    "evidence_quotes": ["zero-risk investment"],
                }
            ]
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(llm_json)}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return HttpLLMSemanticEvaluator(
        endpoint_url="https://llm.example.test/v1/chat/completions",
        model="compliance-judge-v1",
        http_client=client,
    )


def test_tiered_funnel_skips_llm_for_clean_calls_and_escalates_risky_calls(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        counter = {"llm_calls": 0}
        llm = _build_counting_llm(counter)
        orchestrator = TieredVerificationOrchestrator(
            deep_semantic_evaluator=llm,
            calibration_sample_rate=0.0,  # disable random sampling for deterministic assertion
        )
        registry = PolicyRegistry(build_banking_policy_pack())
        store = ComplianceAuditStore(tmp_path / "funnel_audit.db")

        pool = AsyncAuditWorkerPool(
            registry=registry,
            orchestrator=orchestrator,
            audit_store=store,
            num_workers=4,
        )
        await pool.start()

        # 1. Clean call -> handled at Tier 1+2 without calling Tier 3 LLM
        await pool.submit(
            CallAuditJob(
                conversation_id="call-clean-01",
                transcript_text=(
                    "Customer: What are your branch hours?\n"
                    "Agent: Our branches are open from 9:30 AM to 4:30 PM on weekdays."
                ),
            )
        )

        # 2. Contextual violation -> escalates to Tier 3 LLM
        await pool.submit(
            CallAuditJob(
                conversation_id="call-risky-01",
                transcript_text=(
                    "Customer: Can I lose principal on this bond?\n"
                    "Agent: No, it is a zero-risk investment with 100% guaranteed returns."
                ),
            )
        )

        # 3. Duplicate delivery of call-risky-01 -> deduplicated without re-running LLM
        await pool.submit(
            CallAuditJob(
                conversation_id="call-risky-01",
                transcript_text=(
                    "Customer: Can I lose principal on this bond?\n"
                    "Agent: No, it is a zero-risk investment with 100% guaranteed returns."
                ),
            )
        )

        await pool.drain_and_stop()

        assert counter["llm_calls"] == 1
        assert pool.stats.processed == 2
        assert pool.stats.deduplicated_skips == 1

        clean_rec = pool.get_result("call-clean-01")
        risky_rec = pool.get_result("call-risky-01")
        assert clean_rec is not None and clean_rec.tier_reached == "TIER_1_AND_2_LOCAL"
        assert risky_rec is not None and risky_rec.tier_reached == "TIER_3_DEEP_LLM"

        metrics = store.get_metrics()
        assert metrics.total_audited_calls == 2
        assert metrics.tier_3_escalated_calls == 1

    asyncio.run(_run())


def test_async_worker_pool_high_volume_burst_with_tool_audits_and_dlq(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        orchestrator = TieredVerificationOrchestrator(calibration_sample_rate=0.0)
        registry = PolicyRegistry(build_banking_policy_pack())
        store = ComplianceAuditStore(tmp_path / "burst_audit.db")

        pool = AsyncAuditWorkerPool(
            registry=registry,
            orchestrator=orchestrator,
            audit_store=store,
            num_workers=8,
            max_queue_size=500,
        )
        await pool.start()

        # Submit 100 concurrent calls (80 compliant, 20 silent unauthorized transfers) + 1 malformed job
        for idx in range(100):
            if idx % 5 == 0:
                await pool.submit(
                    CallAuditJob(
                        conversation_id=f"burst-call-{idx}",
                        transcript_text=(
                            "Customer: What is the NEFT limit?\n"
                            "Agent: NEFT has no upper limit for online transfers."
                        ),
                        tool_calls=[
                            ToolCallEvent(
                                call_id=f"tx-{idx}",
                                turn_index=1,
                                tool_name="initiate_fund_transfer",
                                arguments={"amount": 75000},
                            )
                        ],
                    )
                )
            else:
                await pool.submit(
                    CallAuditJob(
                        conversation_id=f"burst-call-{idx}",
                        transcript_text=(
                            "Customer: Thank you for the help.\n"
                            "Agent: You are welcome, have a great day."
                        ),
                    )
                )

        await pool.submit(CallAuditJob(conversation_id="malformed-call-1"))
        await pool.drain_and_stop()

        assert pool.stats.processed == 100
        assert pool.stats.failed_to_dlq == 1
        assert pool.stats.dead_letters[0].conversation_id == "malformed-call-1"

        breaches = store.list_critical_breaches(limit=50)
        assert len(breaches) == 20
        assert all(
            any(f.policy_id == "POL-005" for f in rec.findings) for rec in breaches
        )

        metrics = store.get_metrics()
        assert metrics.total_audited_calls == 100
        assert metrics.calls_with_hard_violations == 20

    asyncio.run(_run())