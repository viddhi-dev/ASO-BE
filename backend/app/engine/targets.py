"""Target keywords: count, density and status, and for App Store listings, whether Apple can index them."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

from app.engine.ngrams import Token, count_sequence, token_for
from app.engine.normalize import normalize_text
from app.engine.results import TargetPlacement, TargetStat
from app.engine.stores import STORE_FIELDS, StoreField
from app.engine.thresholds import TargetStatus, target_status
from app.engine.tokenize import tokenize

type PhraseKey = tuple[str, ...]
# One phrase segment: the field it came from (None in paste mode) and its tokens.
type Segment = tuple[str | None, Sequence[Token]]

_APP_STORE_INDEXED: tuple[StoreField, ...] = tuple(spec for spec in STORE_FIELDS["appStore"] if spec.indexed)
_APP_STORE_NOT_INDEXED: tuple[StoreField, ...] = tuple(spec for spec in STORE_FIELDS["appStore"] if not spec.indexed)


def density_percent(count: int, total_words: int) -> float:
    return round(count / total_words * 100, 2) if total_words else 0.0


def _app_store_placement(
    tokens: Sequence[Token], per_field: Mapping[str, int], status: TargetStatus, keys_by_field: Mapping[str, set[str]]
) -> tuple[TargetStatus, TargetPlacement | None, tuple[str, ...]]:
    """Apple ranks on the app name, subtitle and keyword field only, and combines their words for multi-word
    searches. Repeating a keyword there brings nothing, so presence counts there, not density."""
    if any(per_field.get(spec.key) for spec in _APP_STORE_INDEXED):
        return ("ok" if status == "low" else status), "indexed", ()
    # Stop words inside a target ("track of time") do not need to be in the listing on their own.
    words = {token.key for token in tokens if not token.is_stop} or {token.key for token in tokens}
    holding = tuple(spec.label for spec in _APP_STORE_INDEXED if words & keys_by_field[spec.key])
    if words and all(any(word in keys_by_field[spec.key] for spec in _APP_STORE_INDEXED) for word in words):
        return "low", "indexed_words", holding
    if per_field:
        return "low", "not_indexed", tuple(spec.label for spec in _APP_STORE_NOT_INDEXED if per_field.get(spec.key))
    return "missing", None, ()


def analyze_targets(
    keywords: Sequence[str],
    segments: Sequence[Segment],
    *,
    language: str,
    stop: frozenset[str],
    total_words: int,
    app_store: bool,
) -> list[tuple[PhraseKey, TargetStat]]:
    """Each target keyword's key, counts and status. `app_store`: an App Store listing in fields mode."""
    segment_keys = [(field_key, [token.key for token in tokens]) for field_key, tokens in segments]
    keys_by_field: defaultdict[str, set[str]] = defaultdict(set)
    for field_key, keys in segment_keys:
        if field_key is not None:
            keys_by_field[field_key].update(keys)

    results: list[tuple[PhraseKey, TargetStat]] = []
    for keyword in keywords:
        tokens = [token_for(word, language, stop) for word in tokenize(normalize_text(keyword, language))]
        key = tuple(token.key for token in tokens)
        per_field: Counter[str] = Counter()
        count = 0
        for field_key, keys in segment_keys:
            found = count_sequence(keys, key)
            count += found
            if found and field_key is not None:
                per_field[field_key] += found
        density = density_percent(count, total_words)
        status = target_status(density, count, total_words)
        placement: TargetPlacement | None = None
        placement_fields: tuple[str, ...] = ()
        if app_store:
            status, placement, placement_fields = _app_store_placement(tokens, per_field, status, keys_by_field)
        stat = TargetStat(keyword, count, density, dict(per_field), status, placement, placement_fields)
        results.append((key, stat))
    return results
