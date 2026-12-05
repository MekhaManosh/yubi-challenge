"""Transcript parser normalizing JSON payloads and speaker-prefixed text into TranscriptTurns."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from src.ingestion.models import (
    IngestedTranscript,
    IngestionMetadata,
    RawTurnInput,
    SpeakerRole,
    TranscriptFormat,
)
from src.verification.models import TranscriptTurn

# Matches optional leading timestamp like "[00:01:12] " or "(10:42 AM) " followed by "Speaker: text"
_SPEAKER_LINE_RE = re.compile(
    r"^\s*(?:[\[(]\s*\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?\s*[\])]\s*)?"
    r"(?P<speaker>[A-Za-z][A-Za-z0-9 _-]{0,31})\s*:\s*(?P<text>.+)$",
    re.IGNORECASE,
)

# Strip non-printable C0/C1 control chars while keeping tabs/newlines intact
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class TranscriptIngestionError(ValueError):
    """Raised when a raw transcript is empty, malformed, or exceeds configured bounds."""


class TranscriptParser:
    """Normalizes raw conversation inputs into validated, contiguous TranscriptTurn sequences."""

    def __init__(
        self,
        max_turns: int = 500,
        max_turn_chars: int = 8_000,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        if max_turn_chars < 64:
            raise ValueError("max_turn_chars must be >= 64")

        self._max_turns = max_turns
        self._max_turn_chars = max_turn_chars

    def parse(
        self,
        raw_input: str | Sequence[Mapping[str, Any]] | Sequence[RawTurnInput],
        *,
        conversation_id: str = "conv-default",
        fmt: TranscriptFormat = TranscriptFormat.AUTO,
    ) -> IngestedTranscript:
        if isinstance(raw_input, str):
            return self._parse_string(
                raw_text=raw_input,
                conversation_id=conversation_id,
                fmt=fmt,
            )

        if isinstance(raw_input, Sequence):
            return self._parse_structured_sequence(
                items=raw_input,
                conversation_id=conversation_id,
            )

        raise TranscriptIngestionError(
            f"Unsupported transcript input type: {type(raw_input).__name__}"
        )

    def _parse_string(
        self,
        raw_text: str,
        conversation_id: str,
        fmt: TranscriptFormat,
    ) -> IngestedTranscript:
        cleaned = _CONTROL_CHARS_RE.sub("", raw_text).strip()
        if not cleaned:
            raise TranscriptIngestionError("Transcript input is empty")

        if fmt == TranscriptFormat.STRUCTURED or (
            fmt == TranscriptFormat.AUTO and cleaned[0] in {"[", "{"}
        ):
            try:
                decoded = json.loads(cleaned)
            except json.JSONDecodeError as exc:
                if fmt == TranscriptFormat.STRUCTURED:
                    raise TranscriptIngestionError("Invalid JSON transcript payload") from exc
            else:
                return self._parse_json_payload(decoded, conversation_id=conversation_id)

        return self._parse_plain_text(cleaned, conversation_id=conversation_id)

    def _parse_json_payload(
        self,
        decoded: Any,
        conversation_id: str,
    ) -> IngestedTranscript:
        if isinstance(decoded, list):
            return self._parse_structured_sequence(decoded, conversation_id=conversation_id)

        if isinstance(decoded, Mapping):
            resolved_id = str(
                decoded.get("conversation_id")
                or decoded.get("session_id")
                or decoded.get("id")
                or conversation_id
            )
            for key in ("turns", "messages", "utterances", "transcript"):
                if key in decoded and isinstance(decoded[key], list):
                    return self._parse_structured_sequence(
                        decoded[key],
                        conversation_id=resolved_id,
                    )

        raise TranscriptIngestionError(
            "JSON transcript must be a list of turns or an object containing 'turns' or 'messages'"
        )

    def _parse_structured_sequence(
        self,
        items: Sequence[Mapping[str, Any] | RawTurnInput],
        conversation_id: str,
    ) -> IngestedTranscript:
        if not items:
            raise TranscriptIngestionError("Transcript contains zero turns")
        if len(items) > self._max_turns:
            raise TranscriptIngestionError(
                f"Transcript exceeds maximum allowed turns ({len(items)} > {self._max_turns})"
            )

        parsed_items: list[RawTurnInput] = []
        for idx, item in enumerate(items):
            try:
                raw_turn = (
                    item
                    if isinstance(item, RawTurnInput)
                    else RawTurnInput.model_validate(dict(item))
                )
            except Exception as exc:  # noqa: BLE001
                raise TranscriptIngestionError(
                    f"Malformed turn at position {idx}: {exc}"
                ) from exc
            parsed_items.append(raw_turn)

        if all(t.turn_index is not None for t in parsed_items):
            parsed_items.sort(key=lambda t: t.turn_index or 0)

        turns: list[TranscriptTurn] = []
        for contiguous_idx, item in enumerate(parsed_items):
            text = _CONTROL_CHARS_RE.sub("", item.text).strip()
            if not text:
                raise TranscriptIngestionError(f"Turn {contiguous_idx} has empty text")
            if len(text) > self._max_turn_chars:
                raise TranscriptIngestionError(
                    f"Turn {contiguous_idx} exceeds max length ({len(text)} > {self._max_turn_chars})"
                )

            turns.append(
                TranscriptTurn(
                    turn_index=contiguous_idx,
                    speaker=SpeakerRole.from_label(item.speaker),
                    text=text,
                )
            )

        return self._finalize(
            turns=turns,
            conversation_id=conversation_id,
            detected_format=TranscriptFormat.STRUCTURED,
        )

    def _parse_plain_text(
        self,
        cleaned_text: str,
        conversation_id: str,
    ) -> IngestedTranscript:
        raw_turns: list[tuple[SpeakerRole, list[str]]] = []

        for raw_line in cleaned_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            match = _SPEAKER_LINE_RE.match(line)
            if match:
                speaker = SpeakerRole.from_label(match.group("speaker"))
                utterance = match.group("text").strip()
                if utterance:
                    raw_turns.append((speaker, [utterance]))
            else:
                if raw_turns:
                    raw_turns[-1][1].append(line)
                else:
                    raw_turns.append((SpeakerRole.UNKNOWN, [line]))

        if not raw_turns:
            raise TranscriptIngestionError("Transcript contains no parseable utterances")
        if len(raw_turns) > self._max_turns:
            raise TranscriptIngestionError(
                f"Transcript exceeds maximum allowed turns ({len(raw_turns)} > {self._max_turns})"
            )

        turns: list[TranscriptTurn] = []
        for idx, (speaker, parts) in enumerate(raw_turns):
            joined = " ".join(parts).strip()
            if len(joined) > self._max_turn_chars:
                raise TranscriptIngestionError(
                    f"Turn {idx} exceeds max length ({len(joined)} > {self._max_turn_chars})"
                )
            turns.append(
                TranscriptTurn(
                    turn_index=idx,
                    speaker=speaker,
                    text=joined,
                )
            )

        return self._finalize(
            turns=turns,
            conversation_id=conversation_id,
            detected_format=TranscriptFormat.PLAIN_TEXT,
        )

    @staticmethod
    def _finalize(
        turns: list[TranscriptTurn],
        conversation_id: str,
        detected_format: TranscriptFormat,
    ) -> IngestedTranscript:
        agent_count = sum(1 for t in turns if t.speaker == SpeakerRole.AGENT)
        customer_count = sum(1 for t in turns if t.speaker == SpeakerRole.CUSTOMER)
        unknown_count = sum(1 for t in turns if t.speaker == SpeakerRole.UNKNOWN)

        return IngestedTranscript(
            turns=turns,
            metadata=IngestionMetadata(
                conversation_id=conversation_id,
                detected_format=detected_format,
                total_turns=len(turns),
                agent_turns=agent_count,
                customer_turns=customer_count,
                unknown_turns=unknown_count,
            ),
        )