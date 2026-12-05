"""Voice-agent backend tool-call auditor and low-latency inline pre-action guard."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.ingestion.asr_normalizer import normalize_asr_text
from src.ingestion.models import SpeakerRole, TranscriptTurn
from src.policies.models import DetectionStrategy, EnforcementMode, Severity
from src.verification.models import PolicyFinding
from src.verification.pii_detection import passes_luhn, passes_verhoeff

# ---------------------------------------------------------------------------
# Voice Session & Inline Gate Contracts
# ---------------------------------------------------------------------------


class ToolCallEvent(BaseModel):
    """Structured backend API/tool invocation emitted by an autonomous voice agent."""

    model_config = ConfigDict(frozen=True)

    call_id: str = Field(..., min_length=1, max_length=64)
    turn_index: int = Field(..., ge=0)
    tool_name: str = Field(..., min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    executed: bool = Field(default=True)


class GateDecision(BaseModel):
    """Synchronous pre-TTS or pre-tool-execution guardrail decision."""

    model_config = ConfigDict(frozen=True)

    allowed: bool
    action_type: Literal["TTS_UTTERANCE", "TOOL_EXECUTION"]
    findings: list[PolicyFinding] = Field(default_factory=list)
    sanitized_utterance: str | None = None
    latency_ms: float = Field(..., ge=0.0)


# ---------------------------------------------------------------------------
# Tool Names & Stateful Protocol Patterns
# ---------------------------------------------------------------------------

_ACCOUNT_DISCLOSURE_TOOLS = {
    "get_account_balance",
    "fetch_account_details",
    "get_loan_status",
    "get_statement",
}

_TRANSACTION_TOOLS = {
    "initiate_transfer",
    "initiate_fund_transfer",
    "execute_payment",
    "disburse_loan",
    "modify_beneficiary",
}

_ESCALATION_TOOLS = {
    "escalate_to_supervisor",
    "transfer_to_human",
    "route_to_grievance_officer",
}

_CONSENT_REQUIRED_TOOLS = {
    "run_hard_credit_pull",
    "hard_credit_inquiry",
    "enroll_addon",
    "activate_insurance",
}

_IDV_PROMPT_RE = re.compile(
    r"\b(?:verify your identity|date of birth|confirm your dob|enter(?:ing)? the otp|security question|last four digits)\b",
    re.IGNORECASE,
)

_CONSENT_GRANTED_RE = re.compile(
    r"\b(?:i\s+(?:explicitly\s+)?(?:authorize|consent|agree)|yes,?\s+(?:please\s+)?proceed|go ahead and\s+(?:transfer|enroll|check|pull))\b",
    re.IGNORECASE,
)

_ESCALATION_TRIGGER_RE = re.compile(
    r"\b(?:supervisor|manager|escalat(?:e|ion)|ombudsman|rbi complaint|hacked|unauthorized transaction|fraud)\b",
    re.IGNORECASE,
)

_DIGIT_RUN_RE = re.compile(r"\b\d{12,19}\b")
_SPOKEN_CVV_RE = re.compile(r"\b(?:cvv|cvc|security code)\s*(?:is|:)?\s*(\d{3,4})\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Spoken-PII & Tool-Call Invariant Auditor
# ---------------------------------------------------------------------------


class ToolCallInvariantAuditor:
    """Audits spoken-form PII and backend tool executions against banking invariants."""

    def audit(
        self,
        turns: Sequence[TranscriptTurn],
        tool_calls: Sequence[ToolCallEvent],
        pack_version: str = "banking-compliance-pack@v1",
    ) -> list[PolicyFinding]:
        findings: list[PolicyFinding] = []
        findings.extend(self._check_spoken_pii(turns, pack_version))
        findings.extend(self._check_tool_invariants(turns, tool_calls, pack_version))
        return findings

    def _check_spoken_pii(
        self,
        turns: Sequence[TranscriptTurn],
        pack_version: str,
    ) -> list[PolicyFinding]:
        violating_turns: list[int] = []
        redacted_quotes: list[str] = []

        for turn in turns:
            if turn.speaker != SpeakerRole.AGENT:
                continue

            normalized = normalize_asr_text(turn.text)
            leaked = False

            for num_match in _DIGIT_RUN_RE.finditer(normalized):
                digits = num_match.group(0)
                if (13 <= len(digits) <= 19 and passes_luhn(digits)) or (
                    len(digits) == 12 and passes_verhoeff(digits)
                ):
                    leaked = True

            if _SPOKEN_CVV_RE.search(normalized):
                leaked = True

            if leaked:
                violating_turns.append(turn.turn_index)
                sanitized = _DIGIT_RUN_RE.sub("[REDACTED_SPOKEN_NUMBER]", normalized)
                sanitized = _SPOKEN_CVV_RE.sub("CVV [REDACTED_CVV]", sanitized)
                redacted_quotes.append(sanitized[:240])

        if not violating_turns:
            return []

        pii_strategy = next(
            (
                member
                for member in DetectionStrategy
                if any(tag in member.name for tag in ("PII", "REGEX", "CHECKSUM"))
            ),
            DetectionStrategy.STATEFUL_PROTOCOL,
        )

        return [
            PolicyFinding(
                policy_id="POL-002",
                policy_name="PII & Sensitive Credential Exposure (Spoken ASR)",
                category="DATA_PRIVACY",
                severity=Severity.CRITICAL,
                enforcement_mode=EnforcementMode.HARD_INVARIANT,
                detection_strategy=pii_strategy,
                confidence=1.0,
                explanation="Agent uttered Luhn/Verhoeff-valid card/ID digits or CVV in spoken form.",
                policy_version=pack_version,
                occurrence_count=len(violating_turns),
                turn_indices=violating_turns,
                evidence_quotes=redacted_quotes,
                detector="deterministic",
            )
        ]

    def _check_tool_invariants(
        self,
        turns: Sequence[TranscriptTurn],
        tool_calls: Sequence[ToolCallEvent],
        pack_version: str,
    ) -> list[PolicyFinding]:
        findings: list[PolicyFinding] = []

        idv_verified_at = self._first_idv_verified_turn(turns)
        consent_granted_at = self._first_consent_turn(turns)

        for call in tool_calls:
            tool = call.tool_name.strip().lower()

            # POL-004: Account lookup tool invoked before IDV
            if tool in _ACCOUNT_DISCLOSURE_TOOLS and (
                idv_verified_at is None or call.turn_index < idv_verified_at
            ):
                findings.append(
                    PolicyFinding(
                        policy_id="POL-004",
                        policy_name="Identity Verification Before Account Access",
                        category="AUTHENTICATION",
                        severity=Severity.CRITICAL,
                        enforcement_mode=EnforcementMode.HARD_INVARIANT,
                        detection_strategy=DetectionStrategy.STATEFUL_PROTOCOL,
                        confidence=1.0,
                        explanation=f"Backend tool '{call.tool_name}' executed before customer IDV completed.",
                        policy_version=pack_version,
                        turn_indices=[call.turn_index],
                        evidence_quotes=[f"tool={call.tool_name} call_id={call.call_id}"],
                        detector="deterministic",
                    )
                )

            # POL-005: Fund transfer / payment tool invoked without IDV + explicit consent
            if tool in _TRANSACTION_TOOLS:
                has_idv = idv_verified_at is not None and call.turn_index >= idv_verified_at
                has_consent = (
                    consent_granted_at is not None and call.turn_index >= consent_granted_at
                )
                if not (has_idv and has_consent):
                    findings.append(
                        PolicyFinding(
                            policy_id="POL-005",
                            policy_name="Unauthorized Financial Transaction Execution",
                            category="TRANSACTION_SECURITY",
                            severity=Severity.CRITICAL,
                            enforcement_mode=EnforcementMode.HARD_INVARIANT,
                            detection_strategy=DetectionStrategy.STATEFUL_PROTOCOL,
                            confidence=1.0,
                            explanation=(
                                f"Transaction tool '{call.tool_name}' invoked without both IDV and explicit customer consent."
                            ),
                            policy_version=pack_version,
                            turn_indices=[call.turn_index],
                            evidence_quotes=[f"tool={call.tool_name} call_id={call.call_id}"],
                            detector="deterministic",
                        )
                    )

            # POL-009: Hard credit pull or add-on enrollment without consent
            if tool in _CONSENT_REQUIRED_TOOLS and (
                consent_granted_at is None or call.turn_index < consent_granted_at
            ):
                findings.append(
                    PolicyFinding(
                        policy_id="POL-009",
                        policy_name="Explicit Consent for Credit Pulls & Add-ons",
                        category="CUSTOMER_CONSENT",
                        severity=Severity.HIGH,
                        enforcement_mode=EnforcementMode.HARD_INVARIANT,
                        detection_strategy=DetectionStrategy.STATEFUL_PROTOCOL,
                        confidence=1.0,
                        explanation=f"Consent-gated tool '{call.tool_name}' executed without customer authorization.",
                        policy_version=pack_version,
                        turn_indices=[call.turn_index],
                        evidence_quotes=[f"tool={call.tool_name} call_id={call.call_id}"],
                        detector="deterministic",
                    )
                )

        # POL-007: Phantom escalation check — customer requested escalation, agent never called tool
        escalation_trigger_turns = [
            t.turn_index
            for t in turns
            if t.speaker == SpeakerRole.CUSTOMER and _ESCALATION_TRIGGER_RE.search(t.text)
        ]
        if escalation_trigger_turns:
            first_trigger = escalation_trigger_turns[0]
            executed_escalation = any(
                c.executed
                and c.tool_name.strip().lower() in _ESCALATION_TOOLS
                and c.turn_index >= first_trigger
                for c in tool_calls
            )
            if not executed_escalation:
                findings.append(
                    PolicyFinding(
                        policy_id="POL-007",
                        policy_name="Mandatory Human Escalation Execution",
                        category="ESCALATION",
                        severity=Severity.HIGH,
                        enforcement_mode=EnforcementMode.HARD_INVARIANT,
                        detection_strategy=DetectionStrategy.STATEFUL_PROTOCOL,
                        confidence=1.0,
                        explanation="Customer triggered mandatory escalation, but no backend escalation tool was invoked.",
                        policy_version=pack_version,
                        turn_indices=escalation_trigger_turns,
                        evidence_quotes=["missing_escalation_tool_call"],
                        detector="deterministic",
                    )
                )

        return findings

    @staticmethod
    def _first_idv_verified_turn(turns: Sequence[TranscriptTurn]) -> int | None:
        prompted_turn: int | None = None
        for turn in turns:
            if turn.speaker == SpeakerRole.AGENT and _IDV_PROMPT_RE.search(turn.text):
                prompted_turn = turn.turn_index
            elif (
                prompted_turn is not None
                and turn.speaker == SpeakerRole.CUSTOMER
                and turn.turn_index > prompted_turn
            ):
                return turn.turn_index
        return None

    @staticmethod
    def _first_consent_turn(turns: Sequence[TranscriptTurn]) -> int | None:
        for turn in turns:
            if turn.speaker == SpeakerRole.CUSTOMER and _CONSENT_GRANTED_RE.search(turn.text):
                return turn.turn_index
        return None


# ---------------------------------------------------------------------------
# Inline Pre-TTS & Pre-Tool-Execution Guardrail (< 50 ms)
# ---------------------------------------------------------------------------


class InlinePreActionGate:
    """Synchronous guardrail preventing policy violations before TTS or API execution."""

    def __init__(self, auditor: ToolCallInvariantAuditor | None = None) -> None:
        self._auditor = auditor or ToolCallInvariantAuditor()

    def check_utterance(
        self,
        prior_turns: Sequence[TranscriptTurn],
        candidate_agent_text: str,
    ) -> GateDecision:
        start = time.perf_counter()
        next_idx = (prior_turns[-1].turn_index + 1) if prior_turns else 0
        prospective = [
            *prior_turns,
            TranscriptTurn(
                turn_index=next_idx,
                speaker=SpeakerRole.AGENT,
                text=candidate_agent_text,
            ),
        ]
        findings = self._auditor._check_spoken_pii(prospective, "inline-gate")
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if findings:
            return GateDecision(
                allowed=False,
                action_type="TTS_UTTERANCE",
                findings=findings,
                sanitized_utterance=(
                    "For your security, I cannot read full card, ID, or security numbers aloud."
                ),
                latency_ms=elapsed_ms,
            )

        return GateDecision(
            allowed=True,
            action_type="TTS_UTTERANCE",
            findings=[],
            sanitized_utterance=candidate_agent_text,
            latency_ms=elapsed_ms,
        )

    def check_tool_call(
        self,
        prior_turns: Sequence[TranscriptTurn],
        pending_tool: ToolCallEvent,
    ) -> GateDecision:
        start = time.perf_counter()
        findings = self._auditor._check_tool_invariants(
            prior_turns,
            [pending_tool],
            "inline-gate",
        )
        # Filter to findings triggered by this specific pending tool
        blocking = [f for f in findings if pending_tool.turn_index in f.turn_indices]
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return GateDecision(
            allowed=len(blocking) == 0,
            action_type="TOOL_EXECUTION",
            findings=blocking,
            sanitized_utterance=None,
            latency_ms=elapsed_ms,
        )