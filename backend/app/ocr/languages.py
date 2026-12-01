"""Languages the screenshot OCR can read, and the script of each. Importable without any OCR library (the API
validates jobs with it).

Final list from the Phase 2 OCR spike (decision 19): every keyword-engine language except Japanese, Korean and
Chinese (Phase 4). Headline accuracy on the synthetic set is 98-100 % for each of them.
"""

from typing import Literal

type Script = Literal["latin", "cyrillic", "devanagari", "arabic"]

DEFAULT_OCR_LANGUAGE = "en"

# Order is the order GET /screenshots/config lists them.
OCR_LANGUAGES: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "pt": "Portuguese",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "nl": "Dutch",
    "tr": "Turkish",
    "id": "Indonesian",
    "ru": "Russian",
    "hi": "Hindi",
    "ar": "Arabic",
}

# Each script has its own recognition model (app/ocr/rapid.py).
OCR_SCRIPTS: dict[str, Script] = {
    "en": "latin",
    "es": "latin",
    "pt": "latin",
    "fr": "latin",
    "de": "latin",
    "it": "latin",
    "nl": "latin",
    "tr": "latin",
    "id": "latin",
    "ru": "cyrillic",
    "hi": "devanagari",
    "ar": "arabic",
}

# Written right to left: words of one row are joined in that order.
RTL_LANGUAGES: frozenset[str] = frozenset({"ar"})


def is_ocr_supported(language: str) -> bool:
    return language in OCR_LANGUAGES


def is_rtl(language: str) -> bool:
    return language in RTL_LANGUAGES
