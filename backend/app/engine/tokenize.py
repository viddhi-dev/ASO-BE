"""Sentence and phrase segmentation, and Unicode-aware word tokenization.

Uses the third-party `regex` module: the stdlib `re` has no \\p{...} classes and its \\w drops combining
marks, which splits Hindi words apart.
"""

import regex

# A word starts with a letter or digit and keeps its combining marks (Hindi vowel signs, Arabic harakat).
# Hyphens and apostrophes join word characters ("to-do", "don't", but not "'quoted'"); a dot or comma joins
# digits ("4.8", "1,000", "v2.0").
_WORD_CHARS = r"[\p{L}\p{M}\p{N}]*"
_JOINER = r"(?:['\-][\p{L}\p{N}]|(?<=\p{N})[.,]\p{N})"
_TOKEN_RE = regex.compile(rf"[\p{{L}}\p{{N}}]{_WORD_CHARS}(?:{_JOINER}{_WORD_CHARS})*")

# Sentence ends: "!", "?" and their Hindi and Arabic equivalents, and every line break. "." ends a sentence
# when no letter or digit follows ("4.8" and "example.com" stay whole) or when a capital letter follows
# straight away ("Track habits.Build routines"), so this runs before lower-casing.
_SENTENCE_MARKS = "!?\N{DEVANAGARI DANDA}\N{DEVANAGARI DOUBLE DANDA}\N{ARABIC QUESTION MARK}"
_LINE_BREAKS = "\n\r\N{NEXT LINE}\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}"
_SENTENCE_END_RE = regex.compile(rf"[{_SENTENCE_MARKS}]+|\.+(?![\p{{L}}\p{{N}}])|\.+(?=\p{{Lu}})|[{_LINE_BREAKS}]+")

# Phrase ends inside a sentence (not counted as sentences): separators that titles and descriptions use
# between keywords ("Habit Tracker: Daily Planner", "Sleep | Relax", "Calm - Sleep", "rain, ocean, fire").
# A comma between digits stays part of the number ("1,000"); a hyphen only ends a phrase when spaced
# ("habit - tracker"), because "to-do" is one word. En and em dashes never join words.
_PHRASE_MARKS = (
    ";:|\N{BULLET}\N{MIDDLE DOT}\N{TRIANGULAR BULLET}\N{HYPHEN BULLET}\N{BULLET OPERATOR}"
    "\N{ARABIC SEMICOLON}\N{ARABIC COMMA}\N{FIGURE DASH}\N{EN DASH}\N{EM DASH}\N{HORIZONTAL BAR}"
)
_SPACED_HYPHEN = r"(?<=\s)-+(?=\s)"
_PHRASE_END_RE = regex.compile(rf"[{_PHRASE_MARKS}]|(?<!\p{{N}}),|,(?!\p{{N}})|{_SPACED_HYPHEN}")
# The App Store keyword field is a comma-separated list: every comma ends a phrase there, digits or not.
_KEYWORD_FIELD_PHRASE_END_RE = regex.compile(rf"[{_PHRASE_MARKS},]|{_SPACED_HYPHEN}")


def split_sentences(text: str) -> list[str]:
    """Sentences of prepared (not yet lower-cased) text; some can be empty or hold no words."""
    return _SENTENCE_END_RE.split(text)


def split_phrases(sentence: str, *, keyword_field: bool = False) -> list[str]:
    """Pieces of one sentence that a phrase may not cross; some can be empty or hold no words."""
    return (_KEYWORD_FIELD_PHRASE_END_RE if keyword_field else _PHRASE_END_RE).split(sentence)


def split_segments(text: str, *, keyword_field: bool = False) -> list[str]:
    """Every piece of text that a phrase may not cross (sentences, then phrase separators)."""
    return [part for sentence in split_sentences(text) for part in split_phrases(sentence, keyword_field=keyword_field)]


def tokenize(text: str) -> list[str]:
    """Words of already normalized text, in order; punctuation, symbols and emoji are dropped."""
    return _TOKEN_RE.findall(text)
