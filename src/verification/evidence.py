"""Evidence sanitization, deduplication, and PolicyFinding materialization helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from src.policies.models import PolicyDefinition
from src.verification.models import DetectorSource, PolicyFinding
from src.verification.pii_detection import redact_sensitive_text

MAX_EVIDENCE_QUOTE_LENGTH = 240


@dataclass(frozen=True)
class EvidenceMatch:
    """Represents a single turn-level rule match before finding aggregation."""

    turn_index: int
    quote: str
    detail: str = ""


def sanitize_evidence_quote(
    text: str,
    *,
    redact_pii: bool = True,
    max_length: int = MAX_EVIDENCE_QUOTE_LENGTH,
) -> str:
    """Normalize whitespace, optionally mask PII, and bound quote length for audit logs."""
    cleaned = " ".join(text.split())
    if redact_pii:
        cleaned = redact_sensitive_text(cleaned)
    if len(cleaned) <= max_length:
        return cleaned
    return f"{cleaned[: max_length - 3].rstrip()}..."


def build_finding_from_matches(
    policy: PolicyDefinition,
    matches: Sequence[EvidenceMatch],
    *,
    confidence: float,
    explanation: str,
    detector: DetectorSource = "deterministic",
    redact_pii: bool = True,
) -> PolicyFinding:
    """Aggregate turn-level matches into a deduplicated, immutable PolicyFinding."""
    if not matches:
        raise ValueError("Cannot materialize PolicyFinding from empty matches")

    ordered_matches = sorted(matches, key=lambda m: m.turn_index)
    turn_indices = sorted({m.turn_index for m in ordered_matches})
    evidence_quotes = list(
        dict.fromkeys(
            sanitize_evidence_quote(m.quote, redact_pii=redact_pii)
            for m in ordered_matches
            if m.quote.strip()
        )
    )

    return PolicyFinding(
        policy_id=policy.policy_id,
        policy_name=policy.name,
        category=policy.category,
        severity=policy.severity,
        enforcement_mode=policy.enforcement_mode,
        detection_strategy=policy.detection_strategy,
        confidence=confidence,
        explanation=explanation,
        policy_version=policy.version,
        occurrence_count=max(1, len(turn_indices)),
        turn_indices=turn_indices,
        evidence_quotes=evidence_quotes,
        detector=detector,
    )