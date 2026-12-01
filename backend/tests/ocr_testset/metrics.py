"""OCR accuracy metrics for the test set: text normalization, exact match, character accuracy, word recall."""

import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

ARABIC_TATWEEL = "ـ"
DOTTED_I_FOLDED = "i̇"  # casefold() of Turkish capital dotted I (U+0130): i + combining dot above
DROPPED_CATEGORY_PREFIXES = ("P", "S", "C")  # punctuation, symbols, control/format characters


def normalize_text(text: str) -> str:
    """NFKC, case fold, punctuation and symbols removed, whitespace collapsed to one space.

    Letters, combining marks (Devanagari vowel signs, Arabic letters) and digits stay, so a missing matra or
    diacritic still counts as an error.
    """
    folded = unicodedata.normalize("NFKC", text).casefold().replace(DOTTED_I_FOLDED, "i").replace(ARABIC_TATWEEL, "")
    kept = [
        " " if char.isspace() or unicodedata.category(char).startswith(DROPPED_CATEGORY_PREFIXES) else char
        for char in folded
    ]
    return " ".join("".join(kept).split())


def levenshtein(a: str, b: str) -> int:
    """Edit distance (insert, delete, substitute all cost 1)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def words(text: str) -> list[str]:
    return normalize_text(text).split()


@dataclass(slots=True)
class TextScore:
    """Running totals over many (expected, predicted) pairs."""

    pairs: int = 0
    exact: int = 0
    edits: int = 0
    chars: int = 0

    def add(self, expected: str, predicted: str) -> None:
        gold, guess = normalize_text(expected), normalize_text(predicted)
        self.pairs += 1
        self.exact += gold == guess
        self.edits += levenshtein(gold, guess)
        self.chars += max(len(gold), 1)

    @property
    def exact_match(self) -> float:
        return self.exact / self.pairs if self.pairs else 0.0

    @property
    def char_accuracy(self) -> float:
        """1 - CER over all pairs (micro average), floored at 0."""
        return max(0.0, 1 - self.edits / self.chars) if self.chars else 0.0


@dataclass(slots=True)
class WordRecall:
    """Share of expected words (with repeats) that appear in the predicted text."""

    expected: int = 0
    found: int = 0

    def add(self, expected: str, predicted: str | Iterable[str]) -> None:
        guess_text = predicted if isinstance(predicted, str) else " ".join(predicted)
        gold = Counter(words(expected))
        guess = Counter(words(guess_text))
        self.expected += sum(gold.values())
        self.found += sum(min(count, guess[word]) for word, count in gold.items())

    @property
    def recall(self) -> float:
        return self.found / self.expected if self.expected else 0.0
