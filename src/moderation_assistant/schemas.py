"""Pydantic schemas for the 5-step moderation pipeline."""

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class PromptMode(str, Enum):
    DIRECT = "direct"
    CONTEXT_AWARE = "context_aware"


class Label(str, Enum):
    HATEFUL = "hateful"
    NON_HATEFUL = "non-hateful"
    UNCERTAIN = "uncertain"


class AmbiguityLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Recommendation(str, Enum):
    ALLOW = "allow"
    FLAG = "flag"
    REFER_FOR_HUMAN_REVIEW = "refer_for_human_review"


class InputCheckResult(BaseModel):
    cleaned_text: str
    is_valid: bool
    detected_language: str  # ISO code like "zh", "es", "de", or "unknown"
    language_name: str
    is_supported_language: bool
    language_confidence: float = Field(ge=0.0, le=1.0)
    validation_notes: list[str] = Field(default_factory=list)
    contains_possible_pii: bool = False


class RawModelOutput(BaseModel):
    label: Literal["hateful", "non-hateful"]
    explanation: str
    deobfuscated_meaning: str = ""
    speaker_stance: str = ""
    protected_group_target: str = ""
    contextual_ambiguity: str = ""
    ambiguity_level: Literal["low", "medium", "high"] = "low"
    cultural_or_linguistic_context: str = ""
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)


class ModerationResult(BaseModel):
    text: str
    prompt_mode: PromptMode
    detected_language: str
    language_name: str
    is_supported_language: bool
    label: Label
    recommendation: Recommendation
    explanation: str
    contextual_ambiguity: str
    deobfuscated_meaning: str = ""
    speaker_stance: str = ""
    protected_group_target: str = ""
    cultural_or_linguistic_context: str = ""
    ambiguity_level: AmbiguityLevel = AmbiguityLevel.LOW
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    safeguard_triggers: list[str] = Field(default_factory=list)
    raw_model_response: Optional[str] = None
    parse_succeeded: bool = True
