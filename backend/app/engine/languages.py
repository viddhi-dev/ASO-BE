"""Languages the keyword engine can analyze, and which ones simplemma can lemmatize."""

# Whitespace-tokenizable store languages (Phase 1). Order is the order the config endpoint lists them.
SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "pt": "Portuguese",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "nl": "Dutch",
    "ru": "Russian",
    "tr": "Turkish",
    "id": "Indonesian",
    "hi": "Hindi",
    "ar": "Arabic",
}

# Need a word splitter (no spaces between words); planned for Phase 4.
PLANNED_LANGUAGES: dict[str, str] = {
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
}

# simplemma has no Arabic dictionary: Arabic tokens are counted as written.
LEMMA_LANGUAGES: frozenset[str] = frozenset(SUPPORTED_LANGUAGES) - {"ar"}

DEFAULT_LANGUAGE = "en"


def is_supported(language: str) -> bool:
    return language in SUPPORTED_LANGUAGES


def is_planned(language: str) -> bool:
    return language in PLANNED_LANGUAGES
