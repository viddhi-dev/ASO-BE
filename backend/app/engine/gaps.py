"""Keyword gaps: 1- and 2-word keywords the top competitors put in their short indexed fields, and you don't.

Competitors are read from their strongest fields only (App Store: app name + subtitle; Google Play: title +
short description), so a gap is a keyword they chose on purpose, not a word from a long description. Your
listing counts as covering a keyword when any indexed field has it: on the App Store when every word is in
the app name, subtitle or keyword field (Apple combines them); on Google Play when the phrase is in the
title, short description or full description.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from app.engine.density import read_fields
from app.engine.ngrams import Token, has_stop_edge, ngrams
from app.engine.stores import KEYWORD_FIELD, Store

MAX_GAPS = 15
MIN_COMPETITORS = 2  # a keyword only one app uses is a choice, not a pattern
GAP_NGRAM_SIZES = (1, 2)

COMPETITOR_FIELDS: dict[Store, tuple[str, ...]] = {
    "appStore": ("title", "subtitle"),
    "play": ("title", "shortDescription"),
}
YOUR_INDEXED_FIELDS: dict[Store, tuple[str, ...]] = {
    "appStore": ("title", "subtitle", KEYWORD_FIELD),
    "play": ("title", "shortDescription", "fullDescription"),
}

type PhraseKey = tuple[str, ...]


@dataclass(frozen=True, slots=True)
class KeywordGap:
    phrase: str
    words: int
    used_by: int
    app_ids: tuple[str, ...]


@dataclass(slots=True)
class _Use:
    surface: str
    app_ids: list[str] = field(default_factory=list)


def _phrases(segments: Sequence[Sequence[Token]]) -> dict[PhraseKey, str]:
    found: dict[PhraseKey, str] = {}
    for tokens in segments:
        for n in GAP_NGRAM_SIZES:
            for gram in ngrams(tokens, n):
                if has_stop_edge(gram):
                    continue
                found.setdefault(tuple(token.key for token in gram), " ".join(token.surface for token in gram))
    return found


def _covered(store: Store, key: PhraseKey, words: set[str], phrases: set[PhraseKey]) -> bool:
    if store == "appStore":
        return all(word in words for word in key)
    return key in phrases


def keyword_gaps(
    store: Store,
    language: str,
    competitors: Sequence[tuple[str, Mapping[str, str]]],
    yours: Mapping[str, str] | None,
    *,
    limit: int = MAX_GAPS,
) -> list[KeywordGap]:
    """Gaps sorted by how many competitors use them, then 1-word before 2-word, then alphabetically.

    `competitors`: (app ID, listing fields) in rank order. `yours`: your listing fields, or None to list every
    keyword that at least MIN_COMPETITORS apps share.
    """
    uses: dict[PhraseKey, _Use] = {}
    for app_id, listing in competitors:
        short = {key: listing[key] for key in COMPETITOR_FIELDS[store] if listing.get(key)}
        segments = [segment for segs in read_fields(short, language).values() for segment in segs]
        for key, surface in _phrases(segments).items():
            use = uses.setdefault(key, _Use(surface))
            if app_id not in use.app_ids:
                use.app_ids.append(app_id)

    your_words: set[str] = set()
    your_phrases: set[PhraseKey] = set()
    if yours:
        indexed = {key: yours[key] for key in YOUR_INDEXED_FIELDS[store] if yours.get(key)}
        segments = [segment for segs in read_fields(indexed, language).values() for segment in segs]
        your_words = {token.key for segment in segments for token in segment}
        your_phrases = set(_phrases(segments))

    gaps = [
        KeywordGap(use.surface, len(key), len(use.app_ids), tuple(use.app_ids))
        for key, use in uses.items()
        if len(use.app_ids) >= MIN_COMPETITORS and not (yours and _covered(store, key, your_words, your_phrases))
    ]
    gaps.sort(key=lambda gap: (-gap.used_by, gap.words, gap.phrase))
    return gaps[:limit]
