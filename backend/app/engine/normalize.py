"""Text normalization (NFKC, lower case, apostrophe/hyphen variants, emoji glue) and store-style lengths."""

import re
import unicodedata

from app.engine.languages import DEFAULT_LANGUAGE

# Keycap emoji (digit + VS16 + keycap mark) would otherwise leave their digit behind as a word.
_KEYCAP_RE = re.compile("[0-9#*]\N{VARIATION SELECTOR-16}?\N{COMBINING ENCLOSING KEYCAP}")

# NFKC spells these signs out as letters that stick to the word before them ("Tracker™" -> "trackertm"),
# so they become spaces first.
_BEFORE_NFKC: dict[int, str] = {
    0x2122: " ",  # trade mark sign
    0x2120: " ",  # service mark
    0x00AE: " ",  # registered sign
    0x00A9: " ",  # copyright sign
}

# Code points that only glue or style emoji (and invisible joiners): removed so they never end up inside a token.
_REMOVED_CODE_POINTS = [
    0x200C,  # zero width non-joiner
    0x200D,  # zero width joiner (emoji sequences)
    0x2060,  # word joiner
    0xFEFF,  # byte order mark / zero width no-break space
    0x20E3,  # combining enclosing keycap
    0x0640,  # Arabic tatweel: stretches a word for looks ("تـتـبع" is "تتبع")
    *range(0xFE00, 0xFE10),  # variation selectors (emoji vs text style)
    *range(0xE0020, 0xE0080),  # tag characters (subdivision flags)
    *range(0xE0100, 0xE01F0),  # variation selectors supplement
]

_TRANSLATION: dict[int, str | None] = {
    **dict.fromkeys(_REMOVED_CODE_POINTS),
    0x200B: " ",  # zero width space separates words
    0x2010: "-",  # hyphen (NFKC already maps the non-breaking hyphen U+2011 to it)
    0x2018: "'",  # left single quotation mark
    0x2019: "'",  # right single quotation mark, the usual typographic apostrophe
    0x02BC: "'",  # modifier letter apostrophe
}

# Turkish and Azerbaijani pair dotted and dotless i: U+0130 -> "i" and "I" -> U+0131 (dotless). str.lower()
# would give "i" + U+0307 and "i", so "İngilizce" and "ingilizce" would be two keywords.
_TURKIC_LANGUAGES = frozenset({"tr", "az"})
_TURKIC_CASE = str.maketrans(
    {"\N{LATIN CAPITAL LETTER I WITH DOT ABOVE}": "i", "I": "\N{LATIN SMALL LETTER DOTLESS I}"}
)
# Every other language: "İ" is a plain "i" (no stray combining dot above).
_DOTTED_CAPITAL_I = str.maketrans({"\N{LATIN CAPITAL LETTER I WITH DOT ABOVE}": "i"})

# Arabic harakat (short vowels, tanwin, shadda, sukun, ...) and the superscript alef are optional in writing:
# "كِتاب" and "كتاب" are one keyword. Only matching keys drop them; the displayed phrase keeps them.
_ARABIC_DIACRITICS: dict[int, None] = dict.fromkeys([*range(0x064B, 0x0660), 0x0670])


def prepare_text(text: str) -> str:
    """NFKC, unify apostrophes and hyphens, drop emoji glue. Case is kept: some phrase ends need it."""
    text = unicodedata.normalize("NFKC", text.translate(_BEFORE_NFKC))
    return _KEYCAP_RE.sub(" ", text).translate(_TRANSLATION)


def lower_text(text: str, language: str = DEFAULT_LANGUAGE) -> str:
    """Lower case with the language's rules for "I" (Turkish dotless i)."""
    table = _TURKIC_CASE if language in _TURKIC_LANGUAGES else _DOTTED_CAPITAL_I
    return text.translate(table).lower()


def normalize_text(text: str, language: str = DEFAULT_LANGUAGE) -> str:
    """prepare_text() plus lower_text().

    Lower-cased (not case-folded) so the displayed phrase still matches the user's text: casefold() turns
    "straße" into "strasse". Matching keys are case-folded separately with fold().
    """
    return lower_text(prepare_text(text), language)


def fold(token: str) -> str:
    """Case-insensitive matching key for an already normalized token (Arabic harakat ignored)."""
    return token.casefold().translate(_ARABIC_DIACRITICS)


def nfc_length(text: str) -> int:
    """Length as the stores count it: Unicode code points after NFC (e + combining accent counts once)."""
    return len(unicodedata.normalize("NFC", text))


def non_space_length(text: str) -> int:
    return sum(1 for char in unicodedata.normalize("NFC", text) if not char.isspace())
