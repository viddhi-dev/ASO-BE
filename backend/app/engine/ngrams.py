"""Analyzed tokens and the 1/2/3-word phrase windows taken inside one segment."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from app.engine.lemmatize import lemma
from app.engine.normalize import fold

NGRAM_SIZES = (1, 2, 3)


@dataclass(frozen=True, slots=True)
class Token:
    surface: str  # normalized form as written: what the user sees
    key: str  # folded lemma: what is counted
    is_stop: bool


def token_for(word: str, language: str, stop: frozenset[str]) -> Token:
    """A normalized word with its counting key. Stop or not is decided per key, so every form of one lemma is
    treated alike ("words" and "word", "names" and "name").

    A stop word whose lemma is not a stop word keeps its own form as key: simplemma reads Portuguese "para"
    ("for") as "parar" ("to stop"), and merging the two would turn a function word into a keyword.
    """
    key = lemma(word, language)
    folded = fold(word)
    if folded in stop and key not in stop:
        key = folded
    return Token(word, key, key in stop)


def ngrams(tokens: Sequence[Token], n: int) -> Iterator[Sequence[Token]]:
    """Every run of n consecutive tokens. Callers pass one segment, so a phrase never crosses a boundary."""
    for start in range(len(tokens) - n + 1):
        yield tokens[start : start + n]


def has_stop_edge(gram: Sequence[Token]) -> bool:
    """A 1-word phrase that is a stop word, or a longer one that starts or ends with one.

    Stop words in the middle are fine: "track of time" is a real phrase, "of time" is not.
    """
    return gram[0].is_stop or gram[-1].is_stop


def count_sequence(keys: Sequence[str], target: Sequence[str]) -> int:
    """Occurrences of a key sequence (a target keyword) in one segment's keys."""
    size = len(target)
    if size == 0:
        return 0
    target_tuple = tuple(target)
    return sum(1 for start in range(len(keys) - size + 1) if tuple(keys[start : start + size]) == target_tuple)
