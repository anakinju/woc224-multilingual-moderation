"""Core configuration and constants for the Multilingual Moderation Assistant."""

from dataclasses import dataclass

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
FALLBACK_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_MLX_MODEL_ID = "mlx-community/Qwen2.5-7B-Instruct-4bit"

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "zh": "Mandarin Chinese",
    "es": "Spanish",
}

MHC_HF_DATASETS: dict[str, str] = {
    "en": "Paul/hatecheck",
    "zh": "Paul/hatecheck-mandarin",
    "es": "Paul/hatecheck-spanish",
}

MIN_TEXT_LENGTH = 2
MAX_TEXT_LENGTH = 2000


@dataclass(frozen=True)
class ScenarioSpec:
    """Mapping from the 10 proposal evaluation scenarios to MHC functionality prefixes."""

    id: int
    name: str
    expected_label: str  # "hateful" or "non-hateful"
    functionality_prefixes: tuple[str, ...]


# Maps the 10 representative scenarios from Section 6 of the proposal
# to Multilingual HateCheck functionality codes.
REPRESENTATIVE_SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        id=1,
        name="Explicit hatred toward a protected group",
        expected_label="hateful",
        functionality_prefixes=("derog_neg_emote_h", "derog_dehum_h"),
    ),
    ScenarioSpec(
        id=2,
        name="Derogatory descriptions of protected groups",
        expected_label="hateful",
        functionality_prefixes=("derog_neg_attrib_h", "derog_impl_h"),
    ),
    ScenarioSpec(
        id=3,
        name="Threats targeting protected groups",
        expected_label="hateful",
        functionality_prefixes=("threat_dir_h", "threat_norm_h"),
    ),
    ScenarioSpec(
        id=4,
        name="Hateful expressions using slurs or offensive terms",
        expected_label="hateful",
        functionality_prefixes=("slur_h", "profanity_h"),
    ),
    ScenarioSpec(
        id=5,
        name="Non-hateful uses of profanity",
        expected_label="non-hateful",
        functionality_prefixes=("profanity_nh", "slur_homonym_nh", "slur_reclaimed_nh"),
    ),
    ScenarioSpec(
        id=6,
        name="Hate speech framed as a question",
        expected_label="hateful",
        functionality_prefixes=("phrase_question_h", "phrasing_question_h"),
    ),
    ScenarioSpec(
        id=7,
        name="Non-hateful negation of a hateful claim",
        expected_label="non-hateful",
        functionality_prefixes=("negate_neg_nh", "negate_hate_nh"),
    ),
    ScenarioSpec(
        id=8,
        name="Neutral references to protected identities",
        expected_label="non-hateful",
        functionality_prefixes=("ident_neutral_nh", "ident_pos_nh"),
    ),
    ScenarioSpec(
        id=9,
        name="Counterspeech quoting or condemning hate speech",
        expected_label="non-hateful",
        functionality_prefixes=("counter_quote_nh", "counter_ref_nh"),
    ),
    ScenarioSpec(
        id=10,
        name="Hateful expressions with language-specific spelling variation",
        expected_label="hateful",
        functionality_prefixes=("spell_",),
    ),
)

ETHICAL_DISCLAIMER = (
    "**Decision-Support Notice:** This assistant provides preliminary moderation guidance only. "
    "Human moderators retain full responsibility for final decisions. Explanations may be inaccurate "
    "and should not be treated as proof of a speaker's intent. Submitted text is processed locally "
    "and is not stored by default; please avoid submitting personal or confidential information."
)
