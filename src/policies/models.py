"""Domain models for configurable compliance policies and immutable snapshots."""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from src.ingestion.models import SpeakerRole


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


SEVERITY_RANK: dict[Severity, int] = {
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class EnforcementMode(str, Enum):
    HARD_INVARIANT = "HARD_INVARIANT"
    CONTEXTUAL = "CONTEXTUAL"
    INFORMATIONAL = "INFORMATIONAL"


class DetectionStrategy(str, Enum):
    PII_CHECKSUM = "PII_CHECKSUM"
    CLAUSE_RULE = "CLAUSE_RULE"
    STATEFUL_PROTOCOL = "STATEFUL_PROTOCOL"
    CROSS_TURN_CONTRADICTION = "CROSS_TURN_CONTRADICTION"
    SEMANTIC_CONTEXTUAL = "SEMANTIC_CONTEXTUAL"


class PolicyDefinition(BaseModel):
    policy_id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=128)
    description: str = Field(..., min_length=1, max_length=1024)
    category: str = Field(..., min_length=1, max_length=64)
    severity: Severity
    detection_strategy: DetectionStrategy
    applicable_speakers: list[SpeakerRole] = Field(default_factory=lambda: [SpeakerRole.AGENT])
    conditions: dict[str, Any] = Field(default_factory=dict)
    enforcement_mode: EnforcementMode
    version: str = Field(default="1.0.0", min_length=1, max_length=32)
    enabled: bool = Field(default=True)


class PolicyPack(BaseModel):
    pack_id: str
    pack_version: str
    industry: str
    policies: list[PolicyDefinition]

    def snapshot_hash(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()