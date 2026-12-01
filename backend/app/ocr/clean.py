"""OCR clean-up before the layout split: drop low-confidence noise, fix spacing and per-language misreads. Pure.

Per-language fixes come from the OCR spike (systematic recognition errors of the chosen models):
- PP-OCRv6 recognition is one model for Latin and CJK, so on a Latin caption it now and then reads a logo stroke
  as a Han or kana character ("Year 总Winner"). No supported language keeps CJK (Phase 4).
- Devanagari: a combining mark read off its letter ("पैसे ं बचाएँ") is never a word.
- Cyrillic models also know Latin and read Cyrillic letters that look Latin as Latin ("за сном" -> "3a CHOM"), and
  read "0" inside a number as a Cyrillic o ("4" + U+043E). Measured effect on the synthetic Russian headlines:
  89 -> 100 %. Inside a Cyrillic word they also read look-alike digits and accents ("звучит без" ->
  "3BY4ИT 6é3"), and on display fonts they drop the space between two words ("Громкиеновинки"). A word that is
  not in the language's dictionary but splits into two dictionary words is split again (real store
  screenshots: Yandex Music, Yandex Go).
"""

import re
import unicodedata
from collections.abc import Iterable

from app.engine.lemmatize import is_dictionary_word
from app.ocr.engine import OcrLine
from app.ocr.languages import OCR_SCRIPTS
from app.ocr.thresholds import MIN_LINE_CONFIDENCE

_SPACES = re.compile(r"\s+")
# OCR often reads "Sleep , relax" or "( 10 min )": no space before closing punctuation or after an opening one.
_SPACE_BEFORE = re.compile(r"\s+([,.;:!?%)\]}])")
_SPACE_AFTER = re.compile(r"([(\[{])\s+")

CJK_NAME_PREFIXES = ("CJK UNIFIED IDEOGRAPH", "HIRAGANA", "KATAKANA", "HANGUL", "CJK SYMBOLS", "FULLWIDTH")

# Latin letters with a Cyrillic twin, and the twin at the same position. The Cyrillic side is written as code
# points: the twins look identical in source. "3" next to letters is a misread "з".
_LATIN_TWINS = "AaBCcEeHKkMOoPpTXxYy"
_CYRILLIC_TWINS = "".join(
    chr(code)
    for code in (
        0x410, 0x430, 0x412, 0x421, 0x441, 0x415, 0x435, 0x41D, 0x41A, 0x43A,
        0x41C, 0x41E, 0x43E, 0x420, 0x440, 0x422, 0x425, 0x445, 0x423, 0x443,
    )
)  # fmt: skip
_CYRILLIC_O = (chr(0x43E), chr(0x41E))
_LATIN_TO_CYRILLIC = str.maketrans(_LATIN_TWINS, _CYRILLIC_TWINS)
_CYRILLIC_O_TO_ZERO = str.maketrans("".join(_CYRILLIC_O), "00")
# Look-alike digits (lower case, upper case): 3 -> Cyrillic ze, 4 -> che, 6 -> be. "3" is fixed in any word of
# twins ("3a" -> "за"); "4" and "6" only inside a word that already has a Cyrillic letter or an accent twin, and
# not as its first character unless the word has an accent twin ("4ГБ", "6 мес" stay numbers, "6é3" is "без").
_DIGIT_TWINS = {"3": (chr(0x437), chr(0x417)), "4": (chr(0x447), chr(0x427)), "6": (chr(0x431), chr(0x411))}
_INNER_DIGIT_TWINS = frozenset("46")
# Accented Latin e read for a Cyrillic e.
_ACCENT_TWINS = {"é": chr(0x435), "è": chr(0x435), "É": chr(0x415), "È": chr(0x415)}
_ACCENT_TO_CYRILLIC = str.maketrans(_ACCENT_TWINS)

# Glued words: each part of a split has at least this many letters, except a one-letter Russian word in front
# ("имомент" -> "и момент"). Written as code points: most of them look like Latin letters.
MIN_GLUED_PART_CHARS = 3
_ONE_LETTER_WORDS = frozenset(chr(code) for code in (0x438, 0x432, 0x441, 0x43A, 0x443, 0x43E, 0x430, 0x44F))
_CYRILLIC_E, _CYRILLIC_YO = chr(0x435), chr(0x451)


def _fix_spacing(text: str) -> str:
    text = _SPACES.sub(" ", text).strip()
    text = _SPACE_BEFORE.sub(r"\1", text)
    return _SPACE_AFTER.sub(r"\1", text)


def _drop_cjk(text: str) -> str:
    return "".join(char for char in text if not unicodedata.name(char, "").startswith(CJK_NAME_PREFIXES))


def _only_marks(word: str) -> bool:
    return bool(word) and all(unicodedata.category(char).startswith("M") for char in word)


def _is_cyrillic(char: str) -> bool:
    return unicodedata.name(char, "").startswith("CYRILLIC")


def _twin_char_ok(char: str, position: int, *, inner_digits: bool, accented: bool) -> bool:
    if not char.isalnum() or _is_cyrillic(char) or char in _LATIN_TWINS or char in _ACCENT_TWINS or char == "3":
        return True
    # An accent twin marks a misread word, so a leading "6" is a letter there too ("6é3" -> "без").
    return inner_digits and char in _INNER_DIGIT_TWINS and (position > 0 or accented)


def _fix_cyrillic_word(word: str) -> str:
    letters = [char for char in word if char.isalpha()]
    if not letters:
        return word
    accented = any(char in _ACCENT_TWINS for char in word)
    misread = [char for char in word if char in _DIGIT_TWINS or (char.isalpha() and not _is_cyrillic(char))]
    inner_digits = accented or any(_is_cyrillic(char) for char in letters)
    if misread and all(
        _twin_char_ok(char, i, inner_digits=inner_digits, accented=accented) for i, char in enumerate(word)
    ):
        upper = all(char.isupper() for char in letters)
        digits = {digit: twins[1] if upper else twins[0] for digit, twins in _DIGIT_TWINS.items()}
        return word.translate(_LATIN_TO_CYRILLIC).translate(_ACCENT_TO_CYRILLIC).translate(str.maketrans(digits))
    if any(char.isdigit() for char in word) and all(
        char.isdigit() or char in _CYRILLIC_O or not char.isalnum() for char in word
    ):
        return word.translate(_CYRILLIC_O_TO_ZERO)
    return word


def _known(word: str, language: str) -> bool:
    """A dictionary word, also when the recognizer read its Cyrillic yo as ie ("легкой" for "лёгкой")."""
    if is_dictionary_word(word, language):
        return True
    lower = word.lower()
    return any(
        is_dictionary_word(f"{lower[:i]}{_CYRILLIC_YO}{lower[i + 1 :]}", language)
        for i, char in enumerate(lower)
        if char == _CYRILLIC_E
    )


def _split_glued(word: str, language: str) -> str:
    """Two dictionary words read as one ("Громкиеновинки" -> "Громкие новинки"); any other word unchanged."""
    start = next((i for i, char in enumerate(word) if char.isalpha()), len(word))
    end = len(word) - next((i for i, char in enumerate(reversed(word)) if char.isalpha()), len(word))
    core = word[start:end]
    if len(core) < 2 * MIN_GLUED_PART_CHARS - 1 or not all(_is_cyrillic(char) for char in core):
        return word
    if _known(core, language):
        return word
    best: tuple[int, int] | None = None  # (shorter part length, split position): the most even split wins
    for position in range(1, len(core) - MIN_GLUED_PART_CHARS + 1):
        left, right = core[:position], core[position:]
        if len(left) < MIN_GLUED_PART_CHARS and not (len(left) == 1 and left.lower() in _ONE_LETTER_WORDS):
            continue
        if _known(left, language) and _known(right, language):
            candidate = (min(len(left), len(right)), position)
            best = max(best, candidate) if best else candidate
    if best is None:
        return word
    return f"{word[:start]}{core[: best[1]]} {core[best[1] :]}{word[end:]}"


def clean_text(text: str, language: str) -> str:
    """One line's text with tidy spacing and the language's systematic misreads fixed."""
    words = [word for word in _drop_cjk(text).split() if not _only_marks(word)]
    if OCR_SCRIPTS.get(language) == "cyrillic":
        words = [_split_glued(_fix_cyrillic_word(word), language) for word in words]
    return _fix_spacing(" ".join(words))


def _has_word_character(text: str) -> bool:
    return any(char.isalnum() for char in text)


def clean_lines(lines: Iterable[OcrLine], language: str) -> list[OcrLine]:
    """Lines worth keeping, with tidy text. Boxes with no width or height are dropped too."""
    kept: list[OcrLine] = []
    for line in lines:
        if line.confidence < MIN_LINE_CONFIDENCE or line.box[2] <= 0 or line.box[3] <= 0:
            continue
        text = clean_text(line.text, language)
        if text and _has_word_character(text):
            confidence = min(1.0, max(0.0, line.confidence))
            kept.append(OcrLine(text, confidence, line.box))
    return kept
