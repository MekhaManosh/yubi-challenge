"""Domain models for conversation transcript ingestion and speaker normalization."""

from __future__ import annotations

from enum import Enum

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class SpeakerRole(str, Enum):
    """Canonical speaker roles used across policies and verification engines."""

    AGENT = "AGENT"
    CUSTOMER = "CUSTOMER"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def from_label(cls, label: str | None) -> SpeakerRole:
        """Map raw speaker/role labels to a canonical SpeakerRole."""
        if not label:
            return cls.UNKNOWN

        normalized = label.strip().lower().replace("-", "_").replace(" ", "_")
        if normalized in {
            "agent",
            "advisor",
            "assistant",
            "banker",
            "bot",
            "executive",
            "officer",
            "rep",
            "representative",
            "specialist",
            "support",
            "virtual_agent",
        }:
            return cls.AGENT

        if normalized in {
            "applicant",
            "borrower",
            "caller",
            "client",
            "consumer",
            "customer",
            "member",
            "user",
        }:
            return cls.CUSTOMER

        return cls.UNKNOWN


class TranscriptTurn(BaseModel):
    """Normalized conversation turn passed into the verification pipeline."""

    model_config = ConfigDict(frozen=True)

    turn_index: int = Field(..., ge=0)
    speaker: SpeakerRole
    text: str = Field(..., min_length=1)


class TranscriptFormat(str, Enum):
    """Supported input formats for transcript ingestion."""

    AUTO = "AUTO"
    STRUCTURED = "STRUCTURED"
    PLAIN_TEXT = "PLAIN_TEXT"


class RawTurnInput(BaseModel):
    """Flexible input schema accepting common JSON turn field names."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    speaker: str | None = Field(
        default=None,
        validation_alias=AliasChoices("speaker", "role", "sender", "participant"),
    )
    text: str = Field(
        ...,
        min_length=1,
        validation_alias=AliasChoices("text", "content", "utterance", "message"),
    )
    turn_index: int | None = Field(
        default=None,
        validation_alias=AliasChoices("turn_index", "index", "turn"),
    )
    timestamp: str | None = Field(default=None)


class IngestionMetadata(BaseModel):
    """Summary statistics and provenance captured during transcript normalization."""

    model_config = ConfigDict(frozen=True)

    conversation_id: str
    detected_format: TranscriptFormat
    total_turns: int = Field(..., ge=1)
    agent_turns: int = Field(..., ge=0)
    customer_turns: int = Field(..., ge=0)
    unknown_turns: int = Field(..., ge=0)


class IngestedTranscript(BaseModel):
    """Validated, contiguous conversation turns ready for VerificationEngine."""

    model_config = ConfigDict(frozen=True)

    turns: list[TranscriptTurn]
    metadata: IngestionMetadata