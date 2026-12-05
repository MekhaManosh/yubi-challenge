"""Hybrid compliance verification orchestrator enforcing deterministic HARD_INVARIANT precedence."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from src.policies.models import (
    EnforcementMode,
    PolicyDefinition,
    PolicyPack,
    SEVERITY_RANK,
)
from src.verification.models import (
    PolicyFinding,
    SemanticEvaluationResult,
    TranscriptTurn,
    VerificationReport,
)
from src.verification.semantic import DisabledSemanticEvaluator, SemanticEvaluator

logger = logging.getLogger(__name__)


class DeterministicEvaluator(Protocol):
    """Protocol implemented by DeterministicInvariantEngine."""

    def evaluate(
        self,
        turns: Sequence[TranscriptTurn],
        policies: Sequence[PolicyDefinition],
    ) -> list[PolicyFinding]:
        ...


class VerificationEngine:
    """Executes deterministic rules first and enforces strict HARD_INVARIANT immutability."""

    def __init__(
        self,
        deterministic_engine: DeterministicEvaluator,
        semantic_evaluator: SemanticEvaluator | None = None,
        fallback_semantic_evaluator: SemanticEvaluator | None = None,
        min_semantic_confidence: float = 0.65,
    ) -> None:
        if not (0.0 <= min_semantic_confidence <= 1.0):
            raise ValueError("min_semantic_confidence must be between 0.0 and 1.0")

        self._deterministic_engine = deterministic_engine
        self._semantic_evaluator = semantic_evaluator or DisabledSemanticEvaluator()
        self._fallback_semantic_evaluator = fallback_semantic_evaluator
        self._min_semantic_confidence = min_semantic_confidence

    def verify(
        self,
        turns: Sequence[TranscriptTurn],
        policy_pack: PolicyPack,
    ) -> VerificationReport:
        active_policies = [p for p in policy_pack.policies if p.enabled]
        policy_map: dict[str, PolicyDefinition] = {p.policy_id: p for p in active_policies}

        # Step 1: Execute deterministic rules first across all enabled policies.
        raw_deterministic = self._deterministic_engine.evaluate(turns, active_policies)
        deterministic_findings = self._normalize_deterministic_findings(
            findings=raw_deterministic,
            policy_map=policy_map,
        )

        # Partition confirmed HARD_INVARIANT findings so they are locked and immutable.
        locked_hard_invariants: list[PolicyFinding] = [
            f
            for f in deterministic_findings
            if f.enforcement_mode == EnforcementMode.HARD_INVARIANT
        ]
        deterministic_non_hard: list[PolicyFinding] = [
            f
            for f in deterministic_findings
            if f.enforcement_mode != EnforcementMode.HARD_INVARIANT
        ]

        # Step 2: Run semantic evaluation ONLY on enabled non-HARD_INVARIANT policies.
        semantic_eligible_policies = [
            p
            for p in active_policies
            if p.enforcement_mode != EnforcementMode.HARD_INVARIANT
        ]
        semantic_result = self._run_semantic_with_fallback(
            turns=turns,
            policies=semantic_eligible_policies,
        )

        # Step 3: Filter semantic findings so they can NEVER remove, alter, or downgrade
        # confirmed HARD_INVARIANT findings or override canonical policy metadata.
        accepted_semantic = self._filter_and_harden_semantic_findings(
            semantic_result=semantic_result,
            policy_map=policy_map,
            locked_hard_invariants=locked_hard_invariants,
        )

        # Step 4: Merge non-HARD_INVARIANT findings (deterministic takes precedence on overlap).
        merged_contextual = self._merge_non_hard_findings(
            deterministic_findings=deterministic_non_hard,
            semantic_findings=accepted_semantic,
        )

        all_findings = [*locked_hard_invariants, *merged_contextual]
        all_findings.sort(
            key=lambda f: (
                -SEVERITY_RANK[f.severity],
                0 if f.enforcement_mode == EnforcementMode.HARD_INVARIANT else 1,
                f.policy_id,
            )
        )

        hard_count = sum(
            1 for f in all_findings if f.enforcement_mode == EnforcementMode.HARD_INVARIANT
        )
        contextual_count = sum(
            1 for f in all_findings if f.enforcement_mode == EnforcementMode.CONTEXTUAL
        )
        informational_count = sum(
            1 for f in all_findings if f.enforcement_mode == EnforcementMode.INFORMATIONAL
        )

        return VerificationReport(
            pack_id=policy_pack.pack_id,
            pack_version=policy_pack.pack_version,
            policy_snapshot_hash=policy_pack.snapshot_hash(),
            findings=all_findings,
            hard_invariant_violations=hard_count,
            contextual_violations=contextual_count,
            informational_violations=informational_count,
            semantic_telemetry=semantic_result.telemetry,
        )

    def _run_semantic_with_fallback(
        self,
        turns: Sequence[TranscriptTurn],
        policies: Sequence[PolicyDefinition],
    ) -> SemanticEvaluationResult:
        primary_result = self._semantic_evaluator.evaluate(turns, policies)
        if primary_result.telemetry.degraded and self._fallback_semantic_evaluator is not None:
            logger.info(
                "Primary semantic evaluator degraded (%s); invoking fallback evaluator",
                primary_result.telemetry.error_reason,
            )
            fallback_result = self._fallback_semantic_evaluator.evaluate(turns, policies)
            merged_telemetry = fallback_result.telemetry.model_copy(
                update={
                    "degraded": True,
                    "error_reason": (
                        f"primary_degraded({primary_result.telemetry.error_reason}); "
                        f"served_by={fallback_result.telemetry.evaluator}"
                    ),
                    "prompt_injection_detected": (
                        primary_result.telemetry.prompt_injection_detected
                        or fallback_result.telemetry.prompt_injection_detected
                    ),
                    "injection_signals": sorted(
                        set(primary_result.telemetry.injection_signals)
                        | set(fallback_result.telemetry.injection_signals)
                    ),
                }
            )
            return SemanticEvaluationResult(
                findings=fallback_result.findings,
                telemetry=merged_telemetry,
            )
        return primary_result

    @staticmethod
    def _normalize_deterministic_findings(
        findings: Sequence[PolicyFinding],
        policy_map: dict[str, PolicyDefinition],
    ) -> list[PolicyFinding]:
        normalized: list[PolicyFinding] = []
        for finding in findings:
            policy = policy_map.get(finding.policy_id)
            if policy is None:
                continue
            normalized.append(
                finding.model_copy(
                    update={
                        "policy_name": policy.name,
                        "category": policy.category,
                        "severity": policy.severity,
                        "enforcement_mode": policy.enforcement_mode,
                        "policy_version": policy.version,
                        "detector": "deterministic",
                    }
                )
            )
        return normalized

    def _filter_and_harden_semantic_findings(
        self,
        semantic_result: SemanticEvaluationResult,
        policy_map: dict[str, PolicyDefinition],
        locked_hard_invariants: Sequence[PolicyFinding],
    ) -> list[PolicyFinding]:
        locked_policy_ids = {f.policy_id for f in locked_hard_invariants}
        hardened: list[PolicyFinding] = []

        for finding in semantic_result.findings:
            if finding.confidence < self._min_semantic_confidence:
                continue

            policy = policy_map.get(finding.policy_id)
            if policy is None:
                continue

            # Absolute invariant: semantic evaluators can never emit, alter, or touch
            # HARD_INVARIANT policies or findings confirmed by DeterministicInvariantEngine.
            if (
                policy.enforcement_mode == EnforcementMode.HARD_INVARIANT
                or finding.policy_id in locked_policy_ids
            ):
                logger.warning(
                    "Discarded semantic finding targeting HARD_INVARIANT policy %s",
                    finding.policy_id,
                )
                continue

            hardened.append(
                finding.model_copy(
                    update={
                        "policy_name": policy.name,
                        "category": policy.category,
                        "severity": policy.severity,
                        "enforcement_mode": policy.enforcement_mode,
                        "detection_strategy": policy.detection_strategy,
                        "policy_version": policy.version,
                    }
                )
            )

        return hardened

    @staticmethod
    def _merge_non_hard_findings(
        deterministic_findings: Sequence[PolicyFinding],
        semantic_findings: Sequence[PolicyFinding],
    ) -> list[PolicyFinding]:
        by_policy: dict[str, PolicyFinding] = {}

        for det in deterministic_findings:
            existing = by_policy.get(det.policy_id)
            if existing is None:
                by_policy[det.policy_id] = det
            else:
                merged_turns = sorted(set(existing.turn_indices) | set(det.turn_indices))
                merged_quotes = list(
                    dict.fromkeys([*existing.evidence_quotes, *det.evidence_quotes])
                )
                by_policy[det.policy_id] = existing.model_copy(
                    update={
                        "confidence": max(existing.confidence, det.confidence),
                        "occurrence_count": max(
                            existing.occurrence_count + det.occurrence_count,
                            len(merged_turns) or 1,
                        ),
                        "turn_indices": merged_turns,
                        "evidence_quotes": merged_quotes,
                    }
                )

        for sem in semantic_findings:
            existing = by_policy.get(sem.policy_id)
            if existing is None:
                by_policy[sem.policy_id] = sem
            else:
                # Deterministic finding remains primary; enrich turn coverage without downgrading.
                merged_turns = sorted(set(existing.turn_indices) | set(sem.turn_indices))
                merged_quotes = list(
                    dict.fromkeys([*existing.evidence_quotes, *sem.evidence_quotes])
                )
                by_policy[sem.policy_id] = existing.model_copy(
                    update={
                        "confidence": max(existing.confidence, sem.confidence),
                        "occurrence_count": max(
                            existing.occurrence_count,
                            len(merged_turns) or 1,
                        ),
                        "turn_indices": merged_turns,
                        "evidence_quotes": merged_quotes,
                    }
                )

        return list(by_policy.values())