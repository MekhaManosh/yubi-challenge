"""Shared domain models for deterministic and semantic compliance verification."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.ingestion.models import SpeakerRole, TranscriptTurn
from src.policies.models import DetectionStrategy, EnforcementMode, Severity

__all__ = [
    "DetectorSource",
    "PolicyFinding",
    "SemanticEvaluationResult",
    "SemanticEvaluationTelemetry",
    "SpeakerRole",
    "TranscriptTurn",
    "VerificationReport",
]

DetectorSource = Literal["deterministic", "semantic_local", "semantic_llm"]


class PolicyFinding(BaseModel):
    """Immutable compliance violation finding produced by verification."""

    model_config = ConfigDict(frozen=True)

    policy_id: str = Field(..., min_length=1, max_length=64)
    policy_name: str = Field(..., min_length=1, max_length=128)
    category: str = Field(..., min_length=1, max_length=64)
    severity: Severity
    enforcement_mode: EnforcementMode
    detection_strategy: DetectionStrategy
    confidence: float = Field(..., ge=0.0, le=1.0)
    explanation: str = Field(..., min_length=1, max_length=2048)
    policy_version: str = Field(..., min_length=1, max_length=32)
    occurrence_count: int = Field(default=1, ge=1)
    turn_indices: list[int] = Field(default_factory=list)
    evidence_quotes: list[str] = Field(default_factory=list)
    detector: DetectorSource = "deterministic"


class SemanticEvaluationTelemetry(BaseModel):
    """Operational and security telemetry from the semantic evaluation pass."""

    model_config = ConfigDict(frozen=True)

    evaluator: str
    evaluated_policy_ids: list[str] = Field(default_factory=list)
    prompt_injection_detected: bool = False
    injection_signals: list[str] = Field(default_factory=list)
    degraded: bool = False
    error_reason: str | None = None
    latency_ms: float = 0.0


class SemanticEvaluationResult(BaseModel):
    """Container returned by SemanticEvaluator implementations."""

    model_config = ConfigDict(frozen=True)

    findings: list[PolicyFinding] = Field(default_factory=list)
    telemetry: SemanticEvaluationTelemetry


class VerificationReport(BaseModel):
    """Final aggregated compliance verification output for an evaluated transcript."""

    model_config = ConfigDict(frozen=True)

    pack_id: str
    pack_version: str
    policy_snapshot_hash: str
    findings: list[PolicyFinding] = Field(default_factory=list)
    hard_invariant_violations: int = 0
    contextual_violations: int = 0
    informational_violations: int = 0
    semantic_telemetry: SemanticEvaluationTelemetry