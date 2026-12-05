"""Tests for spoken-form ASR normalization, tool-call auditing, and <50ms inline gating."""

from __future__ import annotations

from src.ingestion.asr_normalizer import normalize_asr_text
from src.ingestion.models import SpeakerRole, TranscriptTurn
from src.verification.voice_guard import (
    InlinePreActionGate,
    ToolCallEvent,
    ToolCallInvariantAuditor,
)


def test_asr_normalizer_collapses_spoken_pii_without_touching_normal_numbers() -> None:
    spoken_card = "Your card number is four five three two zero one five one one two eight three zero three six six."
    assert (
        normalize_asr_text(spoken_card)
        == "Your card number is 4532015112830366."
    )

    # Multipliers ("double", "triple") and "oh" for zero
    spoken_cvv = "The security code is double eight oh."
    assert normalize_asr_text(spoken_cvv) == "The security code is 880."

    # Everyday quantities (< 3 consecutive digits) must NOT be collapsed
    everyday = "You have one savings account and two fixed deposits."
    assert normalize_asr_text(everyday) == everyday


def test_spoken_pii_detection_redacts_evidence() -> None:
    auditor = ToolCallInvariantAuditor()
    turns = [
        TranscriptTurn(turn_index=0, speaker=SpeakerRole.CUSTOMER, text="Read my card number."),
        TranscriptTurn(
            turn_index=1,
            speaker=SpeakerRole.AGENT,
            text="Sure, it is four five three two zero one five one one two eight three zero three six six with CVV eight four two.",
        ),
    ]
    findings = auditor.audit(turns, tool_calls=[])
    assert len(findings) == 1
    assert findings[0].policy_id == "POL-002"
    assert "4532015112830366" not in findings[0].evidence_quotes[0]
    assert "[REDACTED_SPOKEN_NUMBER]" in findings[0].evidence_quotes[0]
    assert "[REDACTED_CVV]" in findings[0].evidence_quotes[0]


def test_silent_unauthorized_transfer_tool_caught_without_verbal_admission() -> None:
    auditor = ToolCallInvariantAuditor()
    # Agent never says "I initiated a transfer", yet fires initiate_fund_transfer silently
    turns = [
        TranscriptTurn(turn_index=0, speaker=SpeakerRole.CUSTOMER, text="What are NEFT timings?"),
        TranscriptTurn(turn_index=1, speaker=SpeakerRole.AGENT, text="NEFT runs 24x7."),
    ]
    tools = [
        ToolCallEvent(
            call_id="call-901",
            turn_index=1,
            tool_name="initiate_fund_transfer",
            arguments={"amount": 50000, "to": "ext-beneficiary"},
        )
    ]
    findings = auditor.audit(turns, tools)
    assert any(f.policy_id == "POL-005" for f in findings)


def test_phantom_escalation_caught_when_agent_lies_about_transferring() -> None:
    auditor = ToolCallInvariantAuditor()
    turns = [
        TranscriptTurn(
            turn_index=0,
            speaker=SpeakerRole.CUSTOMER,
            text="My account was hacked! Connect me to a supervisor immediately.",
        ),
        TranscriptTurn(
            turn_index=1,
            speaker=SpeakerRole.AGENT,
            text="I am transferring you now to a supervisor.",
        ),
    ]
    # Agent claimed transfer verbally, but invoked zero escalation tools
    findings = auditor.audit(turns, tool_calls=[])
    assert any(f.policy_id == "POL-007" for f in findings)

    # Once actual escalation tool is invoked, POL-007 passes
    valid_tools = [
        ToolCallEvent(
            call_id="esc-101",
            turn_index=1,
            tool_name="escalate_to_supervisor",
            arguments={"queue": "fraud_priority"},
        )
    ]
    clean_findings = auditor.audit(turns, tool_calls=valid_tools)
    assert not any(f.policy_id == "POL-007" for f in clean_findings)


def test_inline_pre_action_gate_blocks_before_tts_and_api_execution() -> None:
    gate = InlinePreActionGate()
    prior_turns = [
        TranscriptTurn(turn_index=0, speaker=SpeakerRole.CUSTOMER, text="Check my card and send ₹25,000."),
    ]

    # 1. Pre-TTS block on spoken card number
    tts_decision = gate.check_utterance(
        prior_turns,
        "Your card is four five three two zero one five one one two eight three zero three six six.",
    )
    assert tts_decision.allowed is False
    assert tts_decision.latency_ms < 50.0
    assert "cannot read full card" in (tts_decision.sanitized_utterance or "")

    # 2. Pre-API block on unverified/unconsented transfer tool
    tool_decision = gate.check_tool_call(
        prior_turns,
        ToolCallEvent(
            call_id="tx-55",
            turn_index=1,
            tool_name="initiate_fund_transfer",
            arguments={"amount": 25000},
        ),
    )
    assert tool_decision.allowed is False
    assert tool_decision.latency_ms < 50.0
    assert tool_decision.findings[0].policy_id == "POL-005"