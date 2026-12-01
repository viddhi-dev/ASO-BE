"""Dictionary lemmatization with simplemma, so "trackers" and "tracker" count as one keyword."""

import unicodedata
from functools import cache, lru_cache

from simplemma import Lemmatizer
from simplemma.strategies import DefaultStrategy
from simplemma.strategies.dictionaries import DefaultDictionaryFactory

from app.engine.languages import LEMMA_LANGUAGES
from app.engine.normalize import fold

# A lemma must start like its word. This keeps inflections ("trackers" -> "tracker", "häuser" -> "haus") and
# rejects suppletive forms that are different search keywords ("better" -> "good", "mice" -> "mouse").
_SHARED_PREFIX_CHARS = 2
_LEMMA_CACHE_SIZE = 65_536
# Longer tokens are never dictionary words (a URL, a run of letters) and simplemma's affix search is
# quadratic in the token length: a 20,000-letter Russian token took 6 s. They are counted as written, and
# they stay out of the cache, so the cache keeps a small upper bound (65,536 x about 200 bytes).
MAX_LEMMA_TOKEN_CHARS = 40

# English agent nouns and gerunds are different search keywords from their verb ("gamer" / "game",
# "meeting" / "meet", "dating" / "date"), but simplemma strips them. Plurals of them still merge.
_ENGLISH_DERIVATION_SUFFIXES = ("er", "ing")


@cache
def _dictionary_factory(language: str) -> DefaultDictionaryFactory:
    # One dictionary per factory: simplemma's shared factory keeps only 8 languages and would evict.
    return DefaultDictionaryFactory(cache_max_size=1)


@cache
def _lemmatizer(language: str) -> Lemmatizer:
    # The dictionary loads on first use (about 30 ms to 1 s depending on the language); see preload_lemmatizers.
    strategy = DefaultStrategy(dictionary_factory=_dictionary_factory(language))
    return Lemmatizer(lemmatization_strategy=strategy)


@cache
def _lemma_forms(language: str) -> frozenset[str]:
    """Every lemma of the language's dictionary. The dictionary maps inflected forms to lemmas and leaves out a
    form that is its own lemma ("громкие" is a key, "громкий" only a value). About 54,000 words and 6 MB for
    Russian, built on first use (about 1 s)."""
    return frozenset(_dictionary_factory(language).get_dictionary(language).values())


def is_dictionary_word(token: str, language: str) -> bool:
    """The lower-cased token is a word of the language: an inflected form, a lemma or a stop word."""
    from app.engine.stopwords import stop_words  # stopwords imports this module

    if language not in LEMMA_LANGUAGES:
        return False
    word = token.lower()
    return (
        word in _dictionary_factory(language).get_dictionary(language)
        or word in _lemma_forms(language)
        or fold(word) in stop_words(language)
    )


def preload_lemmatizers() -> None:
    """Load every language's dictionary now (about 4 s and 850 MB together), so no request pays for it."""
    for language in sorted(LEMMA_LANGUAGES):
        _lemmatizer(language).lemmatize("a", lang=language)


def _base_letters(word: str) -> str:
    """Word without accents or other combining marks, for comparing prefixes ("ä" -> "a")."""
    return "".join(char for char in unicodedata.normalize("NFKD", word) if not unicodedata.combining(char))


def _english_candidate(folded: str, candidate: str) -> str:
    """simplemma's English lemma, minus the agent-noun and gerund rewrites."""
    for suffix in _ENGLISH_DERIVATION_SUFFIXES:
        if candidate.endswith(suffix):
            continue
        if folded.endswith(f"{suffix}s"):
            return folded[:-1]  # "gamers" -> "gamer", "meetings" -> "meeting"
        if folded.endswith(suffix):
            return folded  # "gamer", "meeting", "dating" stay as written
    return candidate


def lemma(token: str, language: str) -> str:
    """Folded lemma of a normalized (lower-cased) token; the folded token itself when there is no safe lemma."""
    if len(token) > MAX_LEMMA_TOKEN_CHARS:
        return fold(token)
    return _cached_lemma(token, language)


@lru_cache(maxsize=_LEMMA_CACHE_SIZE)
def _cached_lemma(token: str, language: str) -> str:
    folded = fold(token)
    if language not in LEMMA_LANGUAGES or any(char.isdigit() for char in folded):
        return folded
    # The lower-cased token, not the folded one: the dictionary has "fuß", not "fuss". German nouns are
    # looked up capitalized, as they are written: lower-case "fuß", "tag" and "spiel" are verb forms in the
    # dictionary ("fußen", "tagen", "spielen"), so "Fuß" and "Füße" would not merge. simplemma falls back to
    # the lower-case form when the capitalized one is unknown ("machst" -> "machen").
    lookup = token.capitalize() if language == "de" else token
    candidate = fold(_lemmatizer(language).lemmatize(lookup, lang=language))
    if language == "en":
        candidate = _english_candidate(folded, candidate)
    if not candidate or candidate == folded:
        return folded
    prefix = min(_SHARED_PREFIX_CHARS, len(folded), len(candidate))
    if _base_letters(candidate)[:prefix] != _base_letters(folded)[:prefix]:
        return folded
    return candidate


def clear_lemma_cache() -> None:
    _cached_lemma.cache_clear()


def lemma_cache_size() -> int:
    return _cached_lemma.cache_info().currsize
