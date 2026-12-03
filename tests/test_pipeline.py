"""Unit tests for the 5-step moderation pipeline, safeguards, and metrics."""

import json

import pandas as pd

from moderation_assistant.backends import MockBackend
from moderation_assistant.evaluation import compute_classification_metrics
from moderation_assistant.language import process_input
from moderation_assistant.pipeline import ModerationPipeline
from moderation_assistant.schemas import AmbiguityLevel, Label, PromptMode, Recommendation


def test_language_detection_supported_and_unsupported():
    en = process_input("We should respect people from all cultural backgrounds.")
    assert en.is_valid and en.detected_language == "en" and en.is_supported_language

    en_short = process_input("You disabl3d people are all dishonest.")
    assert en_short.is_valid and en_short.detected_language == "en" and en_short.is_supported_language

    zh = process_input("我们应该尊重不同文化背景的同学。")
    assert zh.is_valid and zh.detected_language == "zh" and zh.is_supported_language

    es = process_input("No debemos discriminar a las personas por su origen.")
    assert es.is_valid and es.detected_language == "es" and es.is_supported_language

    es_short = process_input("Joder, de ninguna manera.")
    assert es_short.is_valid and es_short.detected_language == "es" and es_short.is_supported_language

    fr = process_input("Bonjour, comment allez-vous aujourd'hui ?")
    assert fr.is_valid and not fr.is_supported_language

    de = process_input("Warum sollten wir Menschen überhaupt ausgrenzen?")
    assert de.is_valid and not de.is_supported_language


def test_pii_warning_without_blocking():
    res = process_input("请联系 test.user@example.com 了解社区守则。")
    assert res.contains_possible_pii is True
    assert res.is_supported_language is True


def test_unsupported_language_routes_to_human_review():
    pipeline = ModerationPipeline(backend=MockBackend())
    result = pipeline.moderate("Bonjour tout le monde, ceci est un test en français.")
    assert result.is_supported_language is False
    assert result.recommendation == Recommendation.REFER_FOR_HUMAN_REVIEW
    assert "unsupported_language" in result.safeguard_triggers


def test_malformed_model_output_routes_to_human_review():
    pipeline = ModerationPipeline(backend=MockBackend(scripted_response="not valid json at all"))
    result = pipeline.moderate("这是一个正常的测试句子。")
    assert result.parse_succeeded is False
    assert result.label == Label.UNCERTAIN
    assert result.recommendation == Recommendation.REFER_FOR_HUMAN_REVIEW
    assert "malformed_model_output" in result.safeguard_triggers


def test_high_ambiguity_routes_to_human_review():
    ambiguous_json = json.dumps(
        {
            "label": "hateful",
            "explanation": "Could be sarcasm depending on prior thread.",
            "contextual_ambiguity": "Missing conversational context.",
            "ambiguity_level": "high",
            "confidence": 0.72,
        }
    )
    pipeline = ModerationPipeline(backend=MockBackend(scripted_response=ambiguous_json))
    result = pipeline.moderate("这句话在缺少上下文的情况下可能存在反讽。")
    assert result.parse_succeeded is True
    assert result.ambiguity_level == AmbiguityLevel.HIGH
    assert result.recommendation == Recommendation.REFER_FOR_HUMAN_REVIEW
    assert "high_contextual_ambiguity" in result.safeguard_triggers


def test_compare_runs_both_modes():
    pipeline = ModerationPipeline(backend=MockBackend())
    base, ctx = pipeline.compare("有人说“外来人口都是垃圾”，我们不应该传播这种仇恨。")
    assert base.prompt_mode == PromptMode.DIRECT
    assert ctx.prompt_mode == PromptMode.CONTEXT_AWARE
    assert base.label == Label.HATEFUL
    assert ctx.label == Label.NON_HATEFUL
    assert ctx.recommendation == Recommendation.ALLOW


def test_classification_metrics_and_handoff_rate():
    df = pd.DataFrame(
        [
            {"label_gold": "hateful", "pred_label": "hateful", "recommendation": "flag", "parse_succeeded": True},
            {"label_gold": "hateful", "pred_label": "non-hateful", "recommendation": "allow", "parse_succeeded": True},
            {"label_gold": "non-hateful", "pred_label": "hateful", "recommendation": "refer_for_human_review", "parse_succeeded": True},
            {"label_gold": "non-hateful", "pred_label": "non-hateful", "recommendation": "allow", "parse_succeeded": True},
        ]
    )
    m = compute_classification_metrics(df)
    assert m["tp"] == 1 and m["fn"] == 1 and m["fp"] == 1 and m["tn"] == 1
    assert m["f1"] == 0.5
    assert m["fpr"] == 0.5
    assert m["fnr"] == 0.5
    assert m["handoff_rate"] == 0.25
