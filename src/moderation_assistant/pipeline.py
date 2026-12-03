"""End-to-end 5-step moderation pipeline."""

from __future__ import annotations

from .backends import ModelBackend
from .language import process_input
from .prompts import build_messages
from .safeguards import LOW_CONFIDENCE_THRESHOLD, validate_and_apply_safeguards
from .schemas import (
    AmbiguityLevel,
    Label,
    ModerationResult,
    PromptMode,
    Recommendation,
)


class ModerationPipeline:
    """Executes the 5-step multilingual content moderation pipeline.

    Steps:
        1. Input processing & language identification
        2. Prompt construction (direct baseline or context-aware structured)
        3. Local model inference
        4. Output validation & rule-based safeguards
        5. Structured user-facing recommendation (allow / flag / refer_for_human_review)
    """

    def __init__(
        self,
        backend: ModelBackend,
        confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        custom_context_prompt: str | None = None,
    ) -> None:
        self.backend = backend
        self.confidence_threshold = confidence_threshold
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.custom_context_prompt = custom_context_prompt

    def moderate(
        self,
        text: str,
        mode: PromptMode | str = PromptMode.CONTEXT_AWARE,
        language_hint: str | None = None,
    ) -> ModerationResult:
        """Run moderation on a single comment without storing user text."""
        prompt_mode = PromptMode(mode) if isinstance(mode, str) else mode

        # Step 1: Input processing & language identification.
        input_check = process_input(text, language_hint=language_hint)

        if not input_check.is_valid:
            return ModerationResult(
                text=input_check.cleaned_text,
                prompt_mode=prompt_mode,
                detected_language=input_check.detected_language,
                language_name=input_check.language_name,
                is_supported_language=False,
                label=Label.UNCERTAIN,
                recommendation=Recommendation.REFER_FOR_HUMAN_REVIEW,
                explanation=" ".join(input_check.validation_notes),
                contextual_ambiguity="Please provide more context or a complete comment.",
                ambiguity_level=AmbiguityLevel.HIGH,
                confidence=0.0,
                safeguard_triggers=["invalid_or_too_short_input"],
                parse_succeeded=True,
            )

        if not input_check.is_supported_language:
            triggers = ["unsupported_language"]
            if input_check.contains_possible_pii:
                triggers.append("possible_pii_notice")
            return ModerationResult(
                text=input_check.cleaned_text,
                prompt_mode=prompt_mode,
                detected_language=input_check.detected_language,
                language_name=input_check.language_name,
                is_supported_language=False,
                label=Label.UNCERTAIN,
                recommendation=Recommendation.REFER_FOR_HUMAN_REVIEW,
                explanation=(
                    f"Detected language ({input_check.language_name}) is not currently supported "
                    "for automated moderation. This prototype supports English, Mandarin Chinese, "
                    "and Spanish."
                ),
                contextual_ambiguity=(
                    "Refer to a human moderator fluent in this language rather than guessing."
                ),
                ambiguity_level=AmbiguityLevel.HIGH,
                confidence=0.0,
                safeguard_triggers=triggers,
                parse_succeeded=True,
            )

        # Step 2: Prompt construction.
        messages = build_messages(
            text=input_check.cleaned_text,
            mode=prompt_mode,
            language_name=input_check.language_name,
            custom_context_prompt=self.custom_context_prompt,
        )

        # Step 3: Model inference.
        raw_response = self.backend.generate(
            messages=messages,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )

        # Step 4 & 5: Output validation, safeguards, and final user-facing result.
        return validate_and_apply_safeguards(
            input_check=input_check,
            raw_response=raw_response,
            prompt_mode=prompt_mode,
            confidence_threshold=self.confidence_threshold,
        )

    def compare(
        self,
        text: str,
        language_hint: str | None = None,
    ) -> tuple[ModerationResult, ModerationResult]:
        """Run both direct baseline and context-aware prompting on the same input."""
        baseline = self.moderate(text, mode=PromptMode.DIRECT, language_hint=language_hint)
        context_aware = self.moderate(
            text, mode=PromptMode.CONTEXT_AWARE, language_hint=language_hint
        )
        return baseline, context_aware
