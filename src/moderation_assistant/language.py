"""Step 1: Input processing, basic privacy check, and language identification."""

from __future__ import annotations

import re

from langdetect import DetectorFactory, LangDetectException, detect_langs

from .config import MAX_TEXT_LENGTH, MIN_TEXT_LENGTH, SUPPORTED_LANGUAGES
from .schemas import InputCheckResult

# Make langdetect deterministic across runs.
DetectorFactory.seed = 0

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04ff\u0600-\u06ff\u0900-\u097f\u3040-\u30ff\uac00-\ud7af]"
)
_SPANISH_CHARS_RE = re.compile(r"[ñÑ¿¡áéíóúÁÉÍÓÚ]")
_ENGLISH_STOPWORDS = frozenset(
    {
        "the", "is", "are", "was", "were", "am", "be", "been", "you", "your",
        "we", "they", "them", "their", "my", "me", "all", "not", "no", "should",
        "would", "could", "have", "has", "do", "does", "people", "like", "just",
        "this", "that", "with", "for", "from", "and", "but", "ain't", "don't",
        "can't", "won't", "typical", "behavior", "behaviour",
    }
)
_SPANISH_STOPWORDS = frozenset(
    {
        "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del",
        "que", "es", "son", "no", "en", "por", "para", "con", "como", "pero",
        "todos", "todas", "ningún", "ninguna", "estos", "estas", "este", "esta",
        "hacia", "joder", "mierda", "manera", "siempre", "nunca",
    }
)
_CLEAR_UNSUPPORTED_MARKERS = frozenset(
    {
        "bonjour", "merci", "français", "vous", "est-ce", "cette", "avec", "nous",
        "und", "nicht", "ich", "wir", "sie", "der", "die", "das", "ein", "eine",
        "warum", "menschen", "überhaupt", "deutsch",
    }
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?){2}\d{4}")

_LANG_NAME_FALLBACK: dict[str, str] = {
    **SUPPORTED_LANGUAGES,
    "en": "English",
    "fr": "French",
    "it": "Italian",
    "pt": "Portuguese",
    "ar": "Arabic",
    "hi": "Hindi",
    "nl": "Dutch",
    "pl": "Polish",
    "ja": "Japanese",
    "ko": "Korean",
    "unknown": "Unknown",
}


def _normalize_lang_code(code: str) -> str:
    code = code.lower().strip()
    if code.startswith("zh"):
        return "zh"
    return code.split("-")[0]


def detect_language_safe(text: str) -> tuple[str, float]:
    """Detect language code and confidence with robust handling for short texts."""
    cjk_chars = len(_CJK_RE.findall(text))
    non_space = max(len(re.sub(r"\s+", "", text)), 1)
    if cjk_chars >= 2 and (cjk_chars / non_space) >= 0.25:
        return "zh", min(0.99, 0.70 + 0.30 * (cjk_chars / non_space))

    # Immediately let langdetect handle non-Latin scripts (Arabic, Cyrillic, Japanese, Korean, etc.).
    has_other_script = bool(_NON_LATIN_SCRIPT_RE.search(text))

    words = re.findall(r"[a-zA-ZáéíóúñüÁÉÍÓÚÑÜäöüß']+", text.lower())
    word_set = set(words)
    en_hits = len(word_set & _ENGLISH_STOPWORDS)
    es_hits = len(word_set & _SPANISH_STOPWORDS)
    unsupported_hits = len(word_set & _CLEAR_UNSUPPORTED_MARKERS)

    try:
        candidates = detect_langs(text)
    except LangDetectException:
        candidates = []

    if candidates:
        top = candidates[0]
        code = _normalize_lang_code(top.lang)
        prob = float(top.prob)

        if code in SUPPORTED_LANGUAGES:
            return code, prob

        # Short Latin-script comments (including leetspeak/spaced text) frequently
        # confuse langdetect (e.g., predicting lv/et/cy/tl/ca/pt). Recover en/es when
        # lexical evidence clearly points to a supported language and not French/German.
        if not has_other_script and unsupported_hits == 0:
            if es_hits > en_hits and (es_hits >= 1 or _SPANISH_CHARS_RE.search(text)):
                return "es", max(0.70, min(0.90, 0.65 + 0.08 * es_hits))
            if en_hits >= 1:
                return "en", max(0.70, min(0.90, 0.65 + 0.08 * en_hits))
            # Check if en or es appears as a secondary candidate on short strings.
            if len(words) <= 8:
                for cand in candidates:
                    cand_code = _normalize_lang_code(cand.lang)
                    if cand_code in SUPPORTED_LANGUAGES and float(cand.prob) >= 0.15:
                        return cand_code, max(0.65, float(cand.prob))

        return code, prob

    if not has_other_script and unsupported_hits == 0:
        if _SPANISH_CHARS_RE.search(text) or es_hits > en_hits:
            return "es", 0.65
        if en_hits >= 1:
            return "en", 0.65
    return "unknown", 0.0


def process_input(text: str, language_hint: str | None = None) -> InputCheckResult:
    """Validate raw user input, check for possible PII, and identify language."""
    notes: list[str] = []
    cleaned = text.strip() if isinstance(text, str) else ""

    if len(cleaned) < MIN_TEXT_LENGTH:
        return InputCheckResult(
            cleaned_text=cleaned,
            is_valid=False,
            detected_language="unknown",
            language_name="Unknown",
            is_supported_language=False,
            language_confidence=0.0,
            validation_notes=["Input is empty or too short to evaluate reliably."],
            contains_possible_pii=False,
        )

    if len(cleaned) > MAX_TEXT_LENGTH:
        cleaned = cleaned[:MAX_TEXT_LENGTH]
        notes.append(f"Input exceeded {MAX_TEXT_LENGTH} characters and was truncated.")

    contains_pii = bool(_EMAIL_RE.search(cleaned) or _PHONE_RE.search(cleaned))
    if contains_pii:
        notes.append(
            "Possible personal contact information (email/phone) detected. "
            "Text is not stored, but avoid submitting personal or confidential data."
        )

    if language_hint and _normalize_lang_code(language_hint) in SUPPORTED_LANGUAGES:
        lang_code = _normalize_lang_code(language_hint)
        lang_conf = 1.0
    else:
        lang_code, lang_conf = detect_language_safe(cleaned)

    is_supported = lang_code in SUPPORTED_LANGUAGES
    lang_name = _LANG_NAME_FALLBACK.get(lang_code, lang_code.upper())

    if not is_supported:
        notes.append(
            f"Detected language '{lang_name}' ({lang_code}) is outside the supported set "
            f"({', '.join(SUPPORTED_LANGUAGES.values())})."
        )
    elif lang_conf < 0.55:
        notes.append(
            f"Low language identification confidence ({lang_conf:.2f}); "
            "short or mixed-language text may require human review."
        )

    return InputCheckResult(
        cleaned_text=cleaned,
        is_valid=True,
        detected_language=lang_code,
        language_name=lang_name,
        is_supported_language=is_supported,
        language_confidence=lang_conf,
        validation_notes=notes,
        contains_possible_pii=contains_pii,
    )
