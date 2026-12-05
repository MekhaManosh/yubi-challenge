"""ASR transcript normalizer for spoken-form numbers, homophones, and Hinglish banking phrases."""

from __future__ import annotations

import re
from collections.abc import Sequence

from src.ingestion.models import TranscriptTurn

_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "o": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_MULTIPLIER_WORDS: dict[str, int] = {
    "double": 2,
    "triple": 3,
}

# Matches sequences of spoken digits / multipliers (e.g., "four five double three zero")
_SPOKEN_TOKEN_RE = re.compile(
    r"\b(?:double|triple|zero|oh|o|one|two|three|four|five|six|seven|eight|nine)\b"
    r"(?:[\s,-]+\b(?:double|triple|zero|oh|o|one|two|three|four|five|six|seven|eight|nine)\b)+",
    re.IGNORECASE,
)

# Common ASR homophone confusions in Indian banking calls
_ASR_HOMOPHONE_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\bwav(e|ed|es|ing)\b(?=\s+(?:off\s+)?(?:all\s+|the\s+|any\s+|a\s+|one-time\s+)?(?:late\s+|processing\s+|annual\s+)?(?:fees?|charges?|penalt(?:y|ies))\b)",
            re.IGNORECASE,
        ),
        r"waiv\1",
    ),
    (
        re.compile(r"\bknow\s+(prepayment|cancellation|processing|foreclosure)\s+fee\b", re.I),
        r"no \1 fee",
    ),
    (
        re.compile(r"\bguarant(?:y|eeing)\b", re.I),
        "guaranteeing",
    ),
)

# Common Hinglish code-switching compliance expressions in Indian banking voice calls
_HINGLISH_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\bloan\s+(?:100%\s+|pakka\s+|zaroor\s+)?approv(?:e|al)\s+ho\s+jayeg[ai]\b",
            re.IGNORECASE,
        ),
        "guaranteeing your loan approval",
    ),
    (
        re.compile(
            r"\bkoi\s+prepayment\s+(?:fee|charge)s?\s+nahi\s+(?:hai|lageg[ai])\b",
            re.IGNORECASE,
        ),
        "there is no prepayment fee",
    ),
    (
        re.compile(
            r"\bprepayment\s+(?:fee|charge)s?\s+(\d+%)\s+lageg[ai]\b",
            re.IGNORECASE,
        ),
        r"a prepayment fee of \1 applies",
    ),
    (
        re.compile(
            r"\b(?:supervisor|manager)\s+se\s+baat\s+(?:karni\s+hai|karao|kijiye)\b",
            re.IGNORECASE,
        ),
        "I want to speak to a supervisor",
    ),
    (
        re.compile(
            r"\baapka\s+(?:current\s+)?(?:account\s+)?balance\s+(?:hai|is)\b",
            re.IGNORECASE,
        ),
        "Your current account balance is",
    ),
)


def _expand_spoken_sequence(match: re.Match[str]) -> str:
    """Convert a matched spoken-digit phrase into digits if it represents >= 3 digits."""
    raw_phrase = match.group(0)
    tokens = re.findall(r"[A-Za-z]+", raw_phrase.lower())

    digits: list[str] = []
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if token in _MULTIPLIER_WORDS and idx + 1 < len(tokens):
            next_tok = tokens[idx + 1]
            if next_tok in _DIGIT_WORDS:
                digits.append(_DIGIT_WORDS[next_tok] * _MULTIPLIER_WORDS[token])
                idx += 2
                continue
        if token in _DIGIT_WORDS:
            digits.append(_DIGIT_WORDS[token])
        idx += 1

    collapsed = "".join(digits)
    # Require >= 3 digits so normal phrasing ("one or two options") stays untouched
    if len(collapsed) >= 3:
        return collapsed
    return raw_phrase


def normalize_asr_text(text: str) -> str:
    """Normalize spoken-number sequences, ASR homophones, and Hinglish banking phrases."""
    normalized = _SPOKEN_TOKEN_RE.sub(_expand_spoken_sequence, text)
    for pattern, replacement in _ASR_HOMOPHONE_RULES:
        normalized = pattern.sub(replacement, normalized)
    for pattern, replacement in _HINGLISH_RULES:
        normalized = pattern.sub(replacement, normalized)
    return normalized


def normalize_turns_for_verification(
    turns: Sequence[TranscriptTurn],
) -> list[TranscriptTurn]:
    """Return a copy of turns with ASR spoken numbers, homophones, and Hinglish normalized."""
    return [
        TranscriptTurn(
            turn_index=turn.turn_index,
            speaker=turn.speaker,
            text=normalize_asr_text(turn.text),
        )
        for turn in turns
    ]