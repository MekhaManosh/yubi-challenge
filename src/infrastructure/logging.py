"""Structured JSON logging with mandatory recursive PII & credential scrubbing."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:\d[ -]*?){13,19}\b"), "[REDACTED_CARD_OR_ID]"),
    (re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b"), "[REDACTED_AADHAAR]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE), "[REDACTED_PAN]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"(?:\+?\d{1,3}[ -]?)?\b[6-9]\d{9}\b"), "[REDACTED_PHONE]"),
    (
        re.compile(r"(?i)\b(cvv|cvc|pin|mpin|otp|passcode|password)\s*(?:is|:|=)?\s*\d{3,8}\b"),
        r"\1=[REDACTED_SECRET]",
    ),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{12,}"), r"\1[REDACTED_TOKEN]"),
)

_SENSITIVE_FIELD_NAMES = frozenset({
    "raw_text", "content", "transcript", "password", "secret", "api_key",
    "authorization", "ssn", "aadhaar", "pan", "card_number", "cvv", "otp", "pin", "customer_id",
})


def redact_sensitive_text(text: str) -> str:
    if not text:
        return text
    redacted = text
    for pattern, replacement in _REDACTION_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def sanitize_log_payload(value: Any, depth: int = 0) -> Any:
    if depth > 8:
        return "[TRUNCATED]"
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, dict):
        return {
            str(k): ("[REDACTED_FIELD]" if str(k).lower() in _SENSITIVE_FIELD_NAMES else sanitize_log_payload(v, depth + 1))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_log_payload(item, depth + 1) for item in value]
    return value


class PIIRedactingJsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_sensitive_text(record.getMessage()),
        }
        extra_data = getattr(record, "structured_data", None)
        if extra_data is not None:
            payload["data"] = sanitize_log_payload(extra_data)
        if record.exc_info:
            payload["exception"] = redact_sensitive_text(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False, default=str)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(PIIRedactingJsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(level)
    return logger