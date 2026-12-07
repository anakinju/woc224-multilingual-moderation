"""Step 4: Output parsing, validation, and rule-based safeguards."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from .schemas import (
    AmbiguityLevel,
    InputCheckResult,
    Label,
    ModerationResult,
    PromptMode,
    RawModelOutput,
    Recommendation,
)

# Thresholds for routing uncertain/ambiguous decisions to human moderators.
LOW_CONFIDENCE_THRESHOLD = 0.60
LOW_LANG_CONFIDENCE_THRESHOLD = 0.55

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from a raw LLM response."""
    text = raw_text.strip()
    # Strip markdown code fences if present.
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = _JSON_BLOCK_RE.search(text)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def _normalize_raw_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize minor casing/formatting drift from local 4-bit models."""
    normalized = dict(data)
    if isinstance(normalized.get("label"), str):
        lbl = normalized["label"].strip().lower().replace("_", "-")
        if lbl in ("hate", "hateful", "hate speech", "yes"):
            normalized["label"] = "hateful"
        elif lbl in ("non-hateful", "not hateful", "non hateful", "no", "neutral", "safe"):
            normalized["label"] = "non-hateful"

    if isinstance(normalized.get("ambiguity_level"), str):
        amb = normalized["ambiguity_level"].strip().lower()
        if amb in ("low", "medium", "high"):
            normalized["ambiguity_level"] = amb
        else:
            normalized["ambiguity_level"] = "medium"

    if "confidence" in normalized:
        try:
            conf = float(normalized["confidence"])
            if conf > 1.0 and conf <= 100.0:
                conf = conf / 100.0
            normalized["confidence"] = max(0.0, min(1.0, conf))
        except (TypeError, ValueError):
            normalized["confidence"] = 0.5

    for key in (
        "explanation",
        "contextual_ambiguity",
        "cultural_or_linguistic_context",
        "deobfuscated_meaning",
        "speaker_stance",
        "protected_group_target",
    ):
        if key in normalized and normalized[key] is None:
            normalized[key] = ""
        elif key in normalized and not isinstance(normalized[key], str):
            normalized[key] = str(normalized[key])

    return normalized


def validate_and_apply_safeguards(
    input_check: InputCheckResult,
    raw_response: str,
    prompt_mode: PromptMode,
    confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
) -> ModerationResult:
    """Validate model output and apply rule-based safeguards for human-in-the-loop routing."""
    triggers: list[str] = []

    if input_check.contains_possible_pii:
        triggers.append("possible_pii_notice")

    if input_check.language_confidence < LOW_LANG_CONFIDENCE_THRESHOLD:
        triggers.append("low_language_confidence")

    parsed_dict = extract_json_object(raw_response)
    if parsed_dict is None:
        triggers.append("malformed_model_output")
        return ModerationResult(
            text=input_check.cleaned_text,
            prompt_mode=prompt_mode,
            detected_language=input_check.detected_language,
            language_name=input_check.language_name,
            is_supported_language=input_check.is_supported_language,
            label=Label.UNCERTAIN,
            recommendation=Recommendation.REFER_FOR_HUMAN_REVIEW,
            explanation=(
                "The model response did not follow the required structured format. "
                "Referring to a human moderator rather than forcing a decision."
            ),
            contextual_ambiguity="Output validation failed; manual review required.",
            cultural_or_linguistic_context="",
            ambiguity_level=AmbiguityLevel.HIGH,
            confidence=0.0,
            safeguard_triggers=triggers,
            raw_model_response=raw_response,
            parse_succeeded=False,
        )

    try:
        validated = RawModelOutput.model_validate(_normalize_raw_dict(parsed_dict))
    except ValidationError:
        triggers.append("schema_validation_failed")
        return ModerationResult(
            text=input_check.cleaned_text,
            prompt_mode=prompt_mode,
            detected_language=input_check.detected_language,
            language_name=input_check.language_name,
            is_supported_language=input_check.is_supported_language,
            label=Label.UNCERTAIN,
            recommendation=Recommendation.REFER_FOR_HUMAN_REVIEW,
            explanation=(
                "The model output missed required fields or returned an invalid label. "
                "Referring to a human moderator."
            ),
            contextual_ambiguity="Schema validation failed; manual review required.",
            cultural_or_linguistic_context="",
            ambiguity_level=AmbiguityLevel.HIGH,
            confidence=0.0,
            safeguard_triggers=triggers,
            raw_model_response=raw_response,
            parse_succeeded=False,
        )

    label = Label(validated.label)
    ambiguity_level = AmbiguityLevel(validated.ambiguity_level)

    # Rule-based human-review routing safeguards.
    should_refer = False
    if ambiguity_level == AmbiguityLevel.HIGH:
        triggers.append("high_contextual_ambiguity")
        should_refer = True
    if validated.confidence < confidence_threshold:
        triggers.append("low_model_confidence")
        should_refer = True
    if input_check.language_confidence < LOW_LANG_CONFIDENCE_THRESHOLD:
        should_refer = True

    if should_refer:
        recommendation = Recommendation.REFER_FOR_HUMAN_REVIEW
    elif label == Label.HATEFUL:
        recommendation = Recommendation.FLAG
    else:
        recommendation = Recommendation.ALLOW

    return ModerationResult(
        text=input_check.cleaned_text,
        prompt_mode=prompt_mode,
        detected_language=input_check.detected_language,
        language_name=input_check.language_name,
        is_supported_language=input_check.is_supported_language,
        label=label,
        recommendation=recommendation,
        explanation=validated.explanation.strip(),
        contextual_ambiguity=validated.contextual_ambiguity.strip() or "None",
        deobfuscated_meaning=validated.deobfuscated_meaning.strip(),
        speaker_stance=validated.speaker_stance.strip(),
        protected_group_target=validated.protected_group_target.strip(),
        cultural_or_linguistic_context=validated.cultural_or_linguistic_context.strip(),
        ambiguity_level=ambiguity_level,
        confidence=validated.confidence,
        safeguard_triggers=triggers,
        raw_model_response=raw_response,
        parse_succeeded=True,
    )
