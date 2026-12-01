"""App Store waste check: keyword-field characters spent on words Apple already indexes (plan section 21).

Apple indexes the app name, subtitle and keyword field as one pool of words and matches singular and plural
forms, so a word that is already in the name or subtitle, a second form of a keyword-field word, spaces
around commas and stop words all use up the 100 keyword-field characters for nothing. Words are compared by
lemma key (the same key the density tables count by), so "habit" and "habits" match.
"""

import re
from collections.abc import Mapping, Sequence

from app.engine.ngrams import Token
from app.engine.normalize import nfc_length, prepare_text
from app.engine.results import Severity, WasteCheck, WasteCode, WasteIssue
from app.engine.stores import KEYWORD_FIELD

type FieldTokens = Mapping[str, Sequence[Sequence[Token]]]  # field key -> segments -> tokens

_SPACES_AROUND_COMMAS = re.compile(r"\s*,\s*")

# Codes that count as a duplicate word for the score's "zero duplicates" item.
DUPLICATE_CODES: frozenset[WasteCode] = frozenset(
    {"KEYWORD_IN_NAME", "KEYWORD_REPEATED", "PLURAL_REPEATED", "NAME_SUBTITLE_DUPLICATE"}
)

_SEVERITY: dict[WasteCode, Severity] = {
    "KEYWORD_IN_NAME": "medium",
    "KEYWORD_REPEATED": "medium",
    "NAME_SUBTITLE_DUPLICATE": "medium",
    "PLURAL_REPEATED": "low",
    "SPACE_AFTER_COMMA": "low",
    "STOP_WORD_IN_KEYWORDS": "low",
}


def _tokens(fields: FieldTokens, key: str) -> list[Token]:
    return [token for segment in fields.get(key, ()) for token in segment]


def _issue(code: WasteCode, message: str, word: str | None, wasted: int) -> WasteIssue:
    return WasteIssue(code, _SEVERITY[code], message, word, wasted)


def comma_space_chars(keyword_field: str) -> int:
    """Spaces next to commas, plus leading and trailing spaces: characters Apple does not need."""
    text = prepare_text(keyword_field)
    stripped = text.strip()
    tight = _SPACES_AROUND_COMMAS.sub(",", stripped)
    return nfc_length(text) - nfc_length(tight)


def waste_check(fields: Mapping[str, str], tokens: FieldTokens) -> WasteCheck:
    """Waste issues of one App Store listing. `fields`: raw text by field key; `tokens`: the engine's segments.

    Each word is reported once per code. A keyword-field word costs its characters plus one comma.
    """
    issues: list[WasteIssue] = []
    name_keys = {token.key: token.surface for token in _tokens(tokens, "title") if not token.is_stop}
    subtitle_tokens = [token for token in _tokens(tokens, "subtitle") if not token.is_stop]
    subtitle_keys = {token.key: token.surface for token in subtitle_tokens}

    reported: set[tuple[WasteCode, str]] = set()

    def report(code: WasteCode, key: str, message: str, word: str, wasted: int) -> None:
        if (code, key) in reported:
            return
        reported.add((code, key))
        issues.append(_issue(code, message, word, wasted))

    for token in subtitle_tokens:
        if token.key in name_keys:
            report(
                "NAME_SUBTITLE_DUPLICATE",
                token.key,
                f'"{token.surface}" is in both the app name and the subtitle. Apple indexes it once; use the '
                "subtitle space for another keyword.",
                token.surface,
                nfc_length(token.surface) + 1,
            )

    seen: dict[str, str] = {}  # keyword-field key -> first surface form
    for token in _tokens(tokens, KEYWORD_FIELD):
        cost = nfc_length(token.surface) + 1  # the word and its comma
        if token.is_stop:
            report(
                "STOP_WORD_IN_KEYWORDS",
                token.key,
                f'"{token.surface}" is a filler word. It does not help search; remove it from the keyword field.',
                token.surface,
                cost,
            )
            continue
        if token.key in name_keys or token.key in subtitle_keys:
            where = "app name" if token.key in name_keys else "subtitle"
            report(
                "KEYWORD_IN_NAME",
                token.key,
                f'"{token.surface}" is already in the {where}. Apple indexes it from there, so it wastes '
                "keyword-field characters.",
                token.surface,
                cost,
            )
        elif token.key in seen:
            first = seen[token.key]
            if first == token.surface:
                report(
                    "KEYWORD_REPEATED",
                    token.key,
                    f'"{token.surface}" is in the keyword field more than once. Once is enough.',
                    token.surface,
                    cost,
                )
            else:
                report(
                    "PLURAL_REPEATED",
                    token.key,
                    f'"{first}" and "{token.surface}" are forms of the same word. Apple matches plurals, so keep one.',
                    token.surface,
                    cost,
                )
        else:
            seen[token.key] = token.surface

    keyword_field = fields.get(KEYWORD_FIELD) or ""
    spaces = comma_space_chars(keyword_field)
    if spaces:
        issues.append(
            _issue(
                "SPACE_AFTER_COMMA",
                f"{spaces} space{'s' if spaces != 1 else ''} around commas. Apple splits on commas, so write "
                '"word1,word2" without spaces.',
                None,
                spaces,
            )
        )

    return WasteCheck(
        wasted_chars=sum(issue.wasted_chars for issue in issues),
        keyword_field_chars=nfc_length(keyword_field.strip()),
        issues=issues,
    )
