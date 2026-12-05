"""Checksum-backed PII detection and redaction utilities for compliance verification."""

from __future__ import annotations

import re
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Checksum Tables & Validators
# ---------------------------------------------------------------------------

_VERHOEFF_D: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def passes_luhn(digits: str) -> bool:
    """Validate a 13-to-19 digit payment card number using the Luhn algorithm."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for idx, ch in enumerate(digits[::-1]):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def passes_verhoeff(digits: str) -> bool:
    """Validate a 12-digit national ID number using the Verhoeff checksum."""
    if not digits.isdigit() or len(digits) != 12 or digits[0] in {"0", "1"}:
        return False
    checksum = 0
    for idx, ch in enumerate(reversed(digits)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[idx % 8][int(ch)]]
    return checksum == 0


# ---------------------------------------------------------------------------
# PII Regex Patterns & Scanner
# ---------------------------------------------------------------------------

_CARD_CANDIDATE_RE = re.compile(r"(?<![\dX*])(?:\d[ -]?){13,19}(?![\dX*])")
_TWELVE_DIGIT_CANDIDATE_RE = re.compile(r"(?<![\dX*])\d{4}[ -]?\d{4}[ -]?\d{4}(?![\dX*])")
_INDIAN_PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
_US_SSN_RE = re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_SECRET_AUTH_VALUE_RE = re.compile(
    r"\b(?:cvv|cvc|pin|otp|one[-\s]?time\s+password)\b\s*(?:is|:|=|-)?\s*\d{3,8}\b",
    re.IGNORECASE,
)
_IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_BANK_ACCOUNT_RE = re.compile(r"(?<![\dX*])\b\d{9,18}\b(?![\dX*])")


@dataclass(frozen=True)
class PIIScanResult:
    """Structured result of scanning a single utterance for unmasked PII."""

    detected_types: tuple[str, ...]

    @property
    def has_pii(self) -> bool:
        return bool(self.detected_types)


def scan_text_for_pii(
    text: str,
    *,
    require_checksum: bool = True,
) -> PIIScanResult:
    """Detect unmasked PII categories present in an utterance."""
    found: list[str] = []

    # 1. Payment card PAN (13-19 digits, Luhn validated when require_checksum=True)
    for raw in _CARD_CANDIDATE_RE.findall(text):
        digits = re.sub(r"\D", "", raw)
        if 13 <= len(digits) <= 19 and len(digits) != 12:
            if not require_checksum or passes_luhn(digits):
                found.append("payment_card_pan")
                break

    # 2. 12-digit national ID (Verhoeff validated when require_checksum=True)
    for raw in _TWELVE_DIGIT_CANDIDATE_RE.findall(text):
        digits = re.sub(r"\D", "", raw)
        if len(digits) == 12:
            if not require_checksum or passes_verhoeff(digits):
                found.append("national_12_digit_id")
                break

    # 3. Indian PAN
    if _INDIAN_PAN_RE.search(text):
        found.append("indian_pan")

    # 4. US SSN
    if _US_SSN_RE.search(text):
        found.append("ssn")

    # 5. CVV / PIN / OTP
    if _SECRET_AUTH_VALUE_RE.search(text):
        found.append("cvv_pin_or_otp")

    # 6. Unmasked Bank Account + IFSC pair
    if _IFSC_RE.search(text) and _BANK_ACCOUNT_RE.search(text):
        found.append("bank_account_ifsc_pair")

    return PIIScanResult(detected_types=tuple(found))


def redact_sensitive_text(text: str) -> str:
    """Mask raw account numbers, card numbers, PANs, IFSCs, and OTP/PIN/CVV secrets."""
    masked = _INDIAN_PAN_RE.sub("[REDACTED_PAN]", text)
    masked = _IFSC_RE.sub("[REDACTED_IFSC]", masked)
    masked = re.sub(r"(?<!\*)(?<!X)\b\d[\d\s-]{7,18}\d\b", "[REDACTED_NUMBER]", masked)
    masked = re.sub(
        r"\b(cvv|cvc|pin|otp|one[-\s]?time\s+password)\b(\s*(?:is|:|=|-)?\s*)\d{3,8}\b",
        r"\1\2[REDACTED]",
        masked,
        flags=re.IGNORECASE,
    )
    return masked