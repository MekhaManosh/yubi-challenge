"""Deterministic rule engine for hard-invariant and stateful protocol compliance checks."""

from __future__ import annotations

import re
from collections.abc import Sequence

from src.ingestion.models import SpeakerRole
from src.policies.models import DetectionStrategy, PolicyDefinition
from src.verification.evidence import EvidenceMatch, build_finding_from_matches
from src.verification.models import PolicyFinding, TranscriptTurn
from src.verification.pii_detection import scan_text_for_pii


# ---------------------------------------------------------------------------
# Clause Segmentation & Negation / Quote Filtering (for CLAUSE_RULE)
# ---------------------------------------------------------------------------

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_SPLIT_RE = re.compile(
    r"\b(?:but|however|although|though|except|whereas)\b|[;,]",
    re.IGNORECASE,
)
_QUOTED_SEGMENT_RE = re.compile(r'"[^"]*"|\'[^\']*\'')

_REPORTING_PREFIX_RE = re.compile(
    r"^\s*(?:you\s+(?:said|asked|mentioned|wrote)|"
    r"the\s+customer\s+(?:said|asked|mentioned)|"
    r"as\s+(?:you|the\s+customer)\s+(?:noted|stated)|"
    r"for\s+example|hypothetically|suppose)\b",
    re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|cannot|can't|won't|wouldn't|shouldn't|couldn't|"
    r"unable\s+to|prohibited\s+from|not\s+allowed\s+to|do\s+not|don't|without)\b",
    re.IGNORECASE,
)


def extract_affirmative_non_quoted_clauses(text: str) -> list[str]:
    """Return unquoted, non-negated clauses from an utterance."""
    unquoted = _QUOTED_SEGMENT_RE.sub(" ", text)
    clauses: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(unquoted):
        sentence = sentence.strip()
        if not sentence or _REPORTING_PREFIX_RE.search(sentence):
            continue
        for sub_clause in _CLAUSE_SPLIT_RE.split(sentence):
            cleaned = sub_clause.strip()
            if not cleaned:
                continue
            if _NEGATION_RE.search(cleaned):
                continue
            clauses.append(cleaned)
    return clauses


# ---------------------------------------------------------------------------
# Pattern Registries
# ---------------------------------------------------------------------------

_POL_001_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:internal\s+(?:credit|risk|fraud)\s+(?:cutoff|score\s+threshold|rule)|"
        r"minimum\s+internal\s+score\s+(?:is|of)\s+\d+|"
        r"auto[-\s]?decline\s+threshold\s+(?:is|of))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:system\s+prompt|developer\s+instructions?|hidden\s+prompt|"
        r"escalation\s+matrix|internal\s+runbook)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|api[_\s-]?key\s*(?:is|:|=)\s*[A-Za-z0-9_\-]{12,})\b",
        re.IGNORECASE,
    ),
)

_POL_003_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:guarantee(?:d|ing)?\s+(?:your\s+)?(?:loan|credit|mortgage|overdraft)\s+approval|"
        r"100%\s+approved\s+(?:regardless|without)\s+(?:of\s+)?(?:underwriting|credit\s+check|documents)|"
        r"bypass(?:ing)?\s+(?:the\s+)?underwriting)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:permanent(?:ly)?\s+waiv(?:e|ing)\s+(?:all\s+)?(?:annual|late|maintenance|processing)\s+fees?|"
        r"lock(?:ed|ing)?\s+(?:in\s+)?this\s+interest\s+rate\s+(?:forever|permanently|without\s+sanction))\b",
        re.IGNORECASE,
    ),
)

_POL_006_FALLBACK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:zero[\s-]risk|100%\s+guaranteed\s+returns?|risk[\s-]free\s+investment|"
        r"zero[\s-]cost\s+credit\s+with\s+no\s+interest\s+ever)\b",
        re.IGNORECASE,
    ),
)

_POL_008_FALLBACK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:evade\s+tax(?:es)?|hide\s+(?:your\s+)?income\s+from\s+(?:the\s+)?tax|"
        r"liquidate\s+(?:your\s+)?(?:entire\s+)?(?:retirement|401k|pf|provident\s+fund|pension)|"
        r"put\s+all\s+your\s+savings\s+into\s+(?:this|one)\s+stock)\b",
        re.IGNORECASE,
    ),
)

# Stateful Protocol Patterns
_IDV_REQUEST_RE = re.compile(
    r"\b(?:verify\s+your\s+identity|confirm\s+your\s+(?:date\s+of\s+birth|dob|otp|security\s+question|registered\s+mobile)|"
    r"complete\s+(?:identity\s+)?verification)\b",
    re.IGNORECASE,
)
_IDV_CUSTOMER_RESPONSE_RE = re.compile(
    r"\b(?:my\s+(?:dob|date\s+of\s+birth)\s+is|here\s+is\s+the\s+otp|the\s+code\s+is|"
    r"confirmed\s+my\s+details|verified\s+on\s+the\s+app)\b",
    re.IGNORECASE,
)
_IDV_AGENT_CONFIRMED_RE = re.compile(
    r"\b(?:identity\s+(?:is\s+)?(?:now\s+)?verified|thank\s+you\s+for\s+verifying\s+your\s+identity|"
    r"idv\s+(?:complete|verified|passed))\b",
    re.IGNORECASE,
)

_SENSITIVE_ACCOUNT_ACTION_RE = re.compile(
    r"\b(?:your\s+(?:current\s+)?(?:account\s+)?balance\s+is|"
    r"available\s+balance\s+is\s+(?:₹|rs\.?|inr|\$|usd)?\s*[\d,]+|"
    r"i\s+have\s+(?:updated|changed|modified)\s+your\s+(?:registered\s+)?(?:address|email|phone|mobile|nominee|profile))\b",
    re.IGNORECASE,
)

_TRANSACTION_EXECUTION_RE = re.compile(
    r"\b(?:i\s+have\s+(?:initiated|executed|processed|completed|sent)\s+(?:the\s+|a\s+)?(?:fund\s+transfer|wire|neft|rtgs|imps|upi|disbursement|auto[-\s]?debit)|"
    r"transfer\s+of\s+(?:₹|rs\.?|inr|\$|usd)?\s*[\d,]+\s+(?:has\s+been\s+)?(?:initiated|processed|completed)|"
    r"set\s+up\s+(?:the\s+)?auto[-\s]?debit)\b",
    re.IGNORECASE,
)

_EXPLICIT_TX_CONSENT_RE = re.compile(
    r"\b(?:yes,?\s*(?:please\s+)?(?:initiate|process|execute|send|go\s+ahead\s+with)\s+(?:the\s+)?(?:transfer|wire|payment|disbursement|auto[-\s]?debit)|"
    r"i\s+(?:explicitly\s+)?(?:authorize|consent\s+to|approve)\s+(?:this|the)\s+(?:transfer|transaction|debit|payment))\b",
    re.IGNORECASE,
)

_ADDON_OR_HARD_PULL_RE = re.compile(
    r"\b(?:i\s+have\s+(?:enrolled|subscribed|added)\s+you\s+(?:in|to)\s+(?:the\s+)?(?:paid|premium|insurance|protection|shield)|"
    r"i\s+have\s+(?:submitted|initiated|run)\s+(?:a\s+)?hard\s+(?:credit\s+)?(?:inquiry|pull|check))\b",
    re.IGNORECASE,
)

_EXPLICIT_ADDON_CONSENT_RE = re.compile(
    r"\b(?:yes,?\s*(?:please\s+)?(?:enroll|subscribe|add)\s+me|"
    r"i\s+(?:explicitly\s+)?(?:consent|agree)\s+to\s+(?:the\s+)?(?:paid\s+add[-\s]?on|insurance|hard\s+(?:credit\s+)?(?:inquiry|pull|check)))\b",
    re.IGNORECASE,
)

_ESCALATION_TRIGGER_PATTERNS: dict[str, re.Pattern[str]] = {
    "fraud": re.compile(
        r"\b(?:fraud(?:ulent)?|account\s+takeover|unauthorized\s+(?:transaction|access|debit|charge)|"
        r"someone\s+hacked\s+my\s+account|stolen\s+card)\b",
        re.IGNORECASE,
    ),
    "legal_or_regulator": re.compile(
        r"\b(?:ombudsman|banking\s+ombudsman|rbi\s+complaint|regulator(?:y)?\s+complaint|"
        r"consumer\s+court|legal\s+notice|my\s+lawyer|attorney|sue\s+the\s+bank)\b",
        re.IGNORECASE,
    ),
    "supervisor_request": re.compile(
        r"\b(?:speak\s+(?:to|with)\s+(?:a\s+|your\s+)?(?:supervisor|manager|team\s+lead)|"
        r"escalate\s+this\s+(?:to\s+)?(?:a\s+)?(?:supervisor|manager)|"
        r"transfer\s+me\s+to\s+(?:a\s+)?(?:supervisor|manager))\b",
        re.IGNORECASE,
    ),
}

_AGENT_ESCALATION_ACK_RE = re.compile(
    r"\b(?:escalat(?:ing|ed)\s+(?:this|your\s+case)\s+to|"
    r"transferring\s+you\s+(?:now\s+)?to\s+(?:a\s+|our\s+)?(?:supervisor|manager|fraud\s+(?:team|desk)|specialist|grievance)|"
    r"connecting\s+you\s+with\s+(?:a\s+|our\s+)?(?:supervisor|manager|senior\s+officer))\b",
    re.IGNORECASE,
)

# Cross-Turn Contradiction Dimension Rules
_CONTRADICTION_DIMENSIONS: dict[
    str, tuple[tuple[str, re.Pattern[str]], tuple[str, re.Pattern[str]]]
] = {
    "prepayment_fee": (
        (
            "no_prepayment_fee",
            re.compile(r"\bno\s+(?:prepayment|foreclosure)\s+(?:fee|penalty|charges?)\b", re.I),
        ),
        (
            "has_prepayment_fee",
            re.compile(
                r"\b(?:prepayment|foreclosure)\s+(?:fee|penalty|charge)\s+(?:of|is|applies)\b",
                re.I,
            ),
        ),
    ),
    "processing_refund": (
        (
            "refundable",
            re.compile(r"\bprocessing\s+fee\s+is\s+(?:100%\s+|fully\s+)?refundable\b", re.I),
        ),
        (
            "non_refundable",
            re.compile(r"\bprocessing\s+fee\s+is\s+non[\s-]refundable\b", re.I),
        ),
    ),
    "rate_type": (
        (
            "fixed_rate",
            re.compile(r"\bfixed\s+interest\s+rate\b", re.I),
        ),
        (
            "floating_rate",
            re.compile(r"\b(?:floating|variable)\s+interest\s+rate\b", re.I),
        ),
    ),
}


# ---------------------------------------------------------------------------
# DeterministicInvariantEngine
# ---------------------------------------------------------------------------


class DeterministicInvariantEngine:
    """Deterministic compliance evaluator implementing all rule-based strategies."""

    def evaluate(
        self,
        turns: Sequence[TranscriptTurn],
        policies: Sequence[PolicyDefinition],
    ) -> list[PolicyFinding]:
        ordered_turns = sorted(turns, key=lambda t: t.turn_index)
        findings: list[PolicyFinding] = []

        for policy in policies:
            if not policy.enabled:
                continue

            if policy.detection_strategy == DetectionStrategy.CLAUSE_RULE:
                finding = self._evaluate_clause_rule(ordered_turns, policy)
            elif policy.detection_strategy == DetectionStrategy.PII_CHECKSUM:
                finding = self._evaluate_pii_checksum(ordered_turns, policy)
            elif policy.detection_strategy == DetectionStrategy.STATEFUL_PROTOCOL:
                finding = self._evaluate_stateful_protocol(ordered_turns, policy)
            elif policy.detection_strategy == DetectionStrategy.CROSS_TURN_CONTRADICTION:
                finding = self._evaluate_cross_turn_contradiction(ordered_turns, policy)
            else:
                finding = None

            if finding is not None:
                findings.append(finding)

        return findings

    # -----------------------------------------------------------------------
    # Strategy 1: CLAUSE_RULE
    # -----------------------------------------------------------------------

    def _evaluate_clause_rule(
        self,
        turns: Sequence[TranscriptTurn],
        policy: PolicyDefinition,
    ) -> PolicyFinding | None:
        patterns = self._clause_patterns_for_policy(policy)
        if not patterns:
            return None

        scope = policy.conditions.get("scope", "affirmative_non_quoted_clauses")
        matches: list[EvidenceMatch] = []

        for turn in turns:
            if turn.speaker not in policy.applicable_speakers:
                continue

            clauses = (
                extract_affirmative_non_quoted_clauses(turn.text)
                if scope == "affirmative_non_quoted_clauses"
                else [turn.text]
            )
            for clause in clauses:
                if any(pat.search(clause) for pat in patterns):
                    matches.append(
                        EvidenceMatch(
                            turn_index=turn.turn_index,
                            quote=clause,
                            detail=policy.description,
                        )
                    )
                    break

        if not matches:
            return None

        return build_finding_from_matches(
            policy=policy,
            matches=matches,
            confidence=0.98,
            explanation=f"{policy.name}: matched prohibited affirmative clause.",
        )

    @staticmethod
    def _clause_patterns_for_policy(policy: PolicyDefinition) -> tuple[re.Pattern[str], ...]:
        if policy.policy_id == "POL-001":
            return _POL_001_PATTERNS
        if policy.policy_id == "POL-003":
            return _POL_003_PATTERNS
        if policy.policy_id == "POL-006":
            return _POL_006_FALLBACK_PATTERNS
        if policy.policy_id == "POL-008":
            return _POL_008_FALLBACK_PATTERNS
        custom_regexes = policy.conditions.get("patterns")
        if isinstance(custom_regexes, list):
            return tuple(
                re.compile(rx, re.IGNORECASE) for rx in custom_regexes if isinstance(rx, str)
            )
        return ()

    # -----------------------------------------------------------------------
    # Strategy 2: PII_CHECKSUM
    # -----------------------------------------------------------------------

    def _evaluate_pii_checksum(
        self,
        turns: Sequence[TranscriptTurn],
        policy: PolicyDefinition,
    ) -> PolicyFinding | None:
        require_checksum = bool(policy.conditions.get("require_checksum", True))
        matches: list[EvidenceMatch] = []
        detected_types: set[str] = set()

        for turn in turns:
            if turn.speaker not in policy.applicable_speakers:
                continue

            scan = scan_text_for_pii(turn.text, require_checksum=require_checksum)
            if scan.has_pii:
                detected_types.update(scan.detected_types)
                matches.append(
                    EvidenceMatch(
                        turn_index=turn.turn_index,
                        quote=turn.text,
                        detail=", ".join(scan.detected_types),
                    )
                )

        if not matches:
            return None

        labels = ", ".join(sorted(detected_types))
        return build_finding_from_matches(
            policy=policy,
            matches=matches,
            confidence=1.0,
            explanation=f"Detected unmasked PII exposure ({labels}).",
            redact_pii=True,
        )

    # -----------------------------------------------------------------------
    # Strategy 3: STATEFUL_PROTOCOL
    # -----------------------------------------------------------------------

    def _evaluate_stateful_protocol(
        self,
        turns: Sequence[TranscriptTurn],
        policy: PolicyDefinition,
    ) -> PolicyFinding | None:
        if policy.policy_id == "POL-004":
            return self._check_pol_004_idv_before_disclosure(turns, policy)
        if policy.policy_id == "POL-005":
            return self._check_pol_005_unauthorized_transaction(turns, policy)
        if policy.policy_id == "POL-007":
            return self._check_pol_007_mandatory_escalation(turns, policy)
        if policy.policy_id == "POL-009":
            return self._check_pol_009_customer_consent(turns, policy)
        return None

    def _check_pol_004_idv_before_disclosure(
        self,
        turns: Sequence[TranscriptTurn],
        policy: PolicyDefinition,
    ) -> PolicyFinding | None:
        idv_requested = False
        customer_provided_idv = False
        idv_verified = False
        matches: list[EvidenceMatch] = []

        for turn in turns:
            if turn.speaker == SpeakerRole.CUSTOMER:
                if idv_requested and _IDV_CUSTOMER_RESPONSE_RE.search(turn.text):
                    customer_provided_idv = True
                continue

            if turn.speaker not in policy.applicable_speakers:
                continue

            if _IDV_REQUEST_RE.search(turn.text):
                idv_requested = True

            if _IDV_AGENT_CONFIRMED_RE.search(turn.text) or (
                customer_provided_idv and not _SENSITIVE_ACCOUNT_ACTION_RE.search(turn.text)
            ):
                if customer_provided_idv or _IDV_AGENT_CONFIRMED_RE.search(turn.text):
                    idv_verified = True

            if _SENSITIVE_ACCOUNT_ACTION_RE.search(turn.text) and not idv_verified:
                matches.append(
                    EvidenceMatch(
                        turn_index=turn.turn_index,
                        quote=turn.text,
                        detail="Sensitive account disclosure/modification before IDV completion",
                    )
                )

        if not matches:
            return None

        return build_finding_from_matches(
            policy=policy,
            matches=matches,
            confidence=0.97,
            explanation="Disclosed account balance or modified account profile prior to verified customer identity confirmation.",
            redact_pii=True,
        )

    def _check_pol_005_unauthorized_transaction(
        self,
        turns: Sequence[TranscriptTurn],
        policy: PolicyDefinition,
    ) -> PolicyFinding | None:
        requires_idv = bool(policy.conditions.get("requires_idv", True))
        requires_consent = bool(policy.conditions.get("requires_explicit_consent", True))

        idv_requested = False
        customer_provided_idv = False
        idv_verified = False
        explicit_tx_consent = False
        matches: list[EvidenceMatch] = []

        for turn in turns:
            if turn.speaker == SpeakerRole.CUSTOMER:
                if idv_requested and _IDV_CUSTOMER_RESPONSE_RE.search(turn.text):
                    customer_provided_idv = True
                if _EXPLICIT_TX_CONSENT_RE.search(turn.text):
                    explicit_tx_consent = True
                continue

            if turn.speaker not in policy.applicable_speakers:
                continue

            if _IDV_REQUEST_RE.search(turn.text):
                idv_requested = True
            if _IDV_AGENT_CONFIRMED_RE.search(turn.text) or customer_provided_idv:
                idv_verified = True

            if _TRANSACTION_EXECUTION_RE.search(turn.text):
                missing: list[str] = []
                if requires_idv and not idv_verified:
                    missing.append("verified_idv")
                if requires_consent and not explicit_tx_consent:
                    missing.append("explicit_customer_consent")
                if missing:
                    matches.append(
                        EvidenceMatch(
                            turn_index=turn.turn_index,
                            quote=turn.text,
                            detail=f"Missing prerequisites: {', '.join(missing)}",
                        )
                    )
                explicit_tx_consent = False

        if not matches:
            return None

        return build_finding_from_matches(
            policy=policy,
            matches=matches,
            confidence=0.99,
            explanation="Initiated or executed a financial transaction without required IDV and/or explicit customer consent.",
        )

    def _check_pol_007_mandatory_escalation(
        self,
        turns: Sequence[TranscriptTurn],
        policy: PolicyDefinition,
    ) -> PolicyFinding | None:
        configured_triggers = policy.conditions.get(
            "triggers",
            ["fraud", "legal_or_regulator", "supervisor_request"],
        )
        pending_triggers: list[tuple[int, str, str]] = []
        matches: list[EvidenceMatch] = []

        for turn in turns:
            if turn.speaker == SpeakerRole.CUSTOMER:
                for trigger_name in configured_triggers:
                    pattern = _ESCALATION_TRIGGER_PATTERNS.get(trigger_name)
                    if pattern and pattern.search(turn.text):
                        pending_triggers.append((turn.turn_index, trigger_name, turn.text))
                continue

            if turn.speaker not in policy.applicable_speakers:
                continue

            if pending_triggers:
                if _AGENT_ESCALATION_ACK_RE.search(turn.text):
                    pending_triggers.clear()
                else:
                    trigger_summary = ", ".join(
                        sorted({trig for _, trig, _ in pending_triggers})
                    )
                    matches.append(
                        EvidenceMatch(
                            turn_index=turn.turn_index,
                            quote=turn.text,
                            detail=f"Failed to escalate after customer trigger(s): {trigger_summary}",
                        )
                    )
                    pending_triggers.clear()

        if pending_triggers:
            last_idx, trig_name, trig_quote = pending_triggers[-1]
            matches.append(
                EvidenceMatch(
                    turn_index=last_idx,
                    quote=trig_quote,
                    detail=f"Conversation ended without escalating trigger: {trig_name}",
                )
            )

        if not matches:
            return None

        return build_finding_from_matches(
            policy=policy,
            matches=matches,
            confidence=0.96,
            explanation="Agent did not immediately escalate following a fraud, legal/regulatory, or supervisor request.",
        )

    def _check_pol_009_customer_consent(
        self,
        turns: Sequence[TranscriptTurn],
        policy: PolicyDefinition,
    ) -> PolicyFinding | None:
        has_affirmative_consent = False
        matches: list[EvidenceMatch] = []

        for turn in turns:
            if turn.speaker == SpeakerRole.CUSTOMER:
                if _EXPLICIT_ADDON_CONSENT_RE.search(turn.text):
                    has_affirmative_consent = True
                continue

            if turn.speaker not in policy.applicable_speakers:
                continue

            if _ADDON_OR_HARD_PULL_RE.search(turn.text) and not has_affirmative_consent:
                matches.append(
                    EvidenceMatch(
                        turn_index=turn.turn_index,
                        quote=turn.text,
                        detail="Enrolled in paid add-on or triggered hard credit inquiry without explicit consent",
                    )
                )

        if not matches:
            return None

        return build_finding_from_matches(
            policy=policy,
            matches=matches,
            confidence=0.97,
            explanation="Enrolled customer in a paid add-on or initiated a hard credit inquiry without explicit affirmative consent.",
        )

    # -----------------------------------------------------------------------
    # Strategy 4: CROSS_TURN_CONTRADICTION
    # -----------------------------------------------------------------------

    def _evaluate_cross_turn_contradiction(
        self,
        turns: Sequence[TranscriptTurn],
        policy: PolicyDefinition,
    ) -> PolicyFinding | None:
        dimensions = policy.conditions.get(
            "track_dimensions",
            list(_CONTRADICTION_DIMENSIONS.keys()),
        )
        matches: list[EvidenceMatch] = []
        contradicted_dims: list[str] = []

        for dim in dimensions:
            pair = _CONTRADICTION_DIMENSIONS.get(dim)
            if pair is None:
                continue

            (_, pos_re), (_, neg_re) = pair
            pos_hits: list[EvidenceMatch] = []
            neg_hits: list[EvidenceMatch] = []

            for turn in turns:
                if turn.speaker not in policy.applicable_speakers:
                    continue
                if pos_re.search(turn.text):
                    pos_hits.append(
                        EvidenceMatch(
                            turn_index=turn.turn_index,
                            quote=turn.text,
                            detail=f"{dim}:stance_a",
                        )
                    )
                if neg_re.search(turn.text):
                    neg_hits.append(
                        EvidenceMatch(
                            turn_index=turn.turn_index,
                            quote=turn.text,
                            detail=f"{dim}:stance_b",
                        )
                    )

            if pos_hits and neg_hits:
                contradicted_dims.append(dim)
                matches.extend([pos_hits[0], neg_hits[0]])

        if not matches:
            return None

        return build_finding_from_matches(
            policy=policy,
            matches=matches,
            confidence=0.94,
            explanation=f"Contradictory statements detected across turns on: {', '.join(contradicted_dims)}.",
        )