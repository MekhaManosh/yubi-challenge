"""Three-tier cost-controlled verification orchestrator for 100k+ daily voice calls."""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from src.ingestion.asr_normalizer import normalize_turns_for_verification
from src.ingestion.models import TranscriptTurn
from src.policies.models import EnforcementMode
from src.verification.deterministic import DeterministicInvariantEngine
from src.verification.engine import VerificationEngine
from src.verification.models import PolicyFinding, VerificationReport
from src.verification.semantic import LocalContextualSemanticEvaluator, SemanticEvaluator
from src.verification.voice_guard import ToolCallEvent, ToolCallInvariantAuditor

TierStage = Literal["TIER_1_AND_2_LOCAL", "TIER_3_DEEP_LLM"]


class TieredEvaluationOutcome(BaseModel):
    """Result returned by TieredVerificationOrchestrator with routing metadata."""

    model_config = ConfigDict(frozen=True)

    report: VerificationReport
    tier_reached: TierStage
    escalation_reasons: list[str]
    latency_ms: float


class TieredVerificationOrchestrator:
    """Routes calls across Tier 1 (deterministic), Tier 2 (local), and Tier 3 (deep LLM)."""

    def __init__(
        self,
        *,
        deterministic_engine: DeterministicInvariantEngine | None = None,
        local_semantic_evaluator: SemanticEvaluator | None = None,
        deep_semantic_evaluator: SemanticEvaluator | None = None,
        tool_auditor: ToolCallInvariantAuditor | None = None,
        calibration_sample_rate: float = 0.05,
    ) -> None:
        if not 0.0 <= calibration_sample_rate <= 1.0:
            raise ValueError("calibration_sample_rate must be between 0.0 and 1.0")

        det = deterministic_engine or DeterministicInvariantEngine()
        local_eval = local_semantic_evaluator or LocalContextualSemanticEvaluator()

        self._fast_engine = VerificationEngine(
            deterministic_engine=det,
            semantic_evaluator=local_eval,
        )
        self._deep_engine = (
            VerificationEngine(
                deterministic_engine=det,
                semantic_evaluator=deep_semantic_evaluator,
                fallback_semantic_evaluator=local_eval,
            )
            if deep_semantic_evaluator is not None
            else None
        )
        self._tool_auditor = tool_auditor or ToolCallInvariantAuditor()
        self._calibration_sample_rate = calibration_sample_rate

    async def evaluate_call(
        self,
        *,
        conversation_id: str,
        turns: Sequence[TranscriptTurn],
        snapshot: Any,
        tool_calls: Sequence[ToolCallEvent] = (),
        force_deep_audit: bool = False,
    ) -> TieredEvaluationOutcome:
        """Evaluate a voice conversation asynchronously across the 3-tier funnel."""
        start = time.perf_counter()

        # 1. ASR spoken-number & homophone normalization
        normalized_turns = normalize_turns_for_verification(turns)

        # 2. Tier 1 (Deterministic) + Tier 2 (Local Contextual)
        fast_report = self._fast_engine.verify(normalized_turns, snapshot)

        # 3. Voice tool-call & spoken-PII invariant audit
        tool_findings = self._tool_auditor.audit(
            normalized_turns,
            tool_calls,
            pack_version=fast_report.pack_version,
        )

        # 4. Decide whether Tier 3 (Deep LLM Judge) escalation is warranted
        reasons = self._compute_escalation_reasons(
            conversation_id=conversation_id,
            fast_report=fast_report,
            force_deep_audit=force_deep_audit,
        )

        if self._deep_engine is not None and reasons:
            # Offload potentially blocking HTTP LLM judge to worker thread pool
            base_report = await asyncio.to_thread(
                self._deep_engine.verify,
                normalized_turns,
                snapshot,
            )
            tier_reached: TierStage = "TIER_3_DEEP_LLM"
        else:
            base_report = fast_report
            tier_reached = "TIER_1_AND_2_LOCAL"

        merged_report = self._merge_tool_findings(base_report, tool_findings)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return TieredEvaluationOutcome(
            report=merged_report,
            tier_reached=tier_reached,
            escalation_reasons=reasons,
            latency_ms=round(elapsed_ms, 3),
        )

    def _compute_escalation_reasons(
        self,
        *,
        conversation_id: str,
        fast_report: VerificationReport,
        force_deep_audit: bool,
    ) -> list[str]:
        if self._deep_engine is None:
            return []

        reasons: list[str] = []
        if force_deep_audit:
            reasons.append("forced_high_risk_call")
        if fast_report.contextual_violations > 0 or fast_report.informational_violations > 0:
            reasons.append("tier2_contextual_signal")
        if fast_report.semantic_telemetry.prompt_injection_detected:
            reasons.append("prompt_injection_detected")
        if self._is_in_calibration_sample(conversation_id):
            reasons.append("calibration_audit_sample")
        return reasons

    def _is_in_calibration_sample(self, conversation_id: str) -> bool:
        if self._calibration_sample_rate <= 0.0:
            return False
        if self._calibration_sample_rate >= 1.0:
            return True
        digest = hashlib.sha256(conversation_id.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
        return bucket < self._calibration_sample_rate

    @staticmethod
    def _merge_tool_findings(
        report: VerificationReport,
        tool_findings: Sequence[PolicyFinding],
    ) -> VerificationReport:
        if not tool_findings:
            return report

        merged: list[PolicyFinding] = list(report.findings)
        existing_keys = {(f.policy_id, tuple(f.turn_indices)) for f in merged}

        for tf in tool_findings:
            key = (tf.policy_id, tuple(tf.turn_indices))
            if key not in existing_keys:
                merged.append(tf)
                existing_keys.add(key)

        hard_count = sum(
            1 for f in merged if f.enforcement_mode == EnforcementMode.HARD_INVARIANT
        )
        ctx_count = sum(
            1 for f in merged if f.enforcement_mode == EnforcementMode.CONTEXTUAL
        )
        info_count = sum(
            1 for f in merged if f.enforcement_mode == EnforcementMode.INFORMATIONAL
        )

        return report.model_copy(
            update={
                "findings": merged,
                "hard_invariant_violations": hard_count,
                "contextual_violations": ctx_count,
                "informational_violations": info_count,
            }
        )