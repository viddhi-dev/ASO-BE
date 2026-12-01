"""Warning builders: field limits and indexing, target keyword use, high density and keyword stuffing."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from app.engine.results import DensityWarning, FieldStat, Severity, TargetStat
from app.engine.stores import STORE_NAMES, Store
from app.engine.thresholds import (
    HIGH_DENSITY_PERCENT,
    STUFFING_DENSITY_PERCENT,
    TARGET_OK_MIN_PERCENT,
    DensityLevel,
)

_SEVERITY_ORDER: dict[Severity, int] = {"high": 0, "medium": 1, "low": 2}
_HEALTHY_RANGE = f"{TARGET_OK_MIN_PERCENT:g}-{HIGH_DENSITY_PERCENT:g}%"


@dataclass(frozen=True, slots=True)
class FlaggedPhrase:
    phrase: str
    count: int
    density: float
    level: DensityLevel


def _percent(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _times(count: int) -> str:
    return "1 time" if count == 1 else f"{count} times"


def field_warnings(store: Store, fields: Iterable[FieldStat]) -> list[DensityWarning]:
    store_name = STORE_NAMES[store]
    warnings: list[DensityWarning] = []
    for item in fields:
        if item.status == "over":
            message = f"{item.label} is {item.length} characters; the {store_name} limit is {item.limit}."
            warnings.append(DensityWarning("FIELD_OVER_LIMIT", "high", message, field=item.field))
        if item.status == "empty" and item.indexed:
            message = f"{item.label} is empty. {store_name} indexes it for search, so it is unused keyword space."
            warnings.append(DensityWarning("FIELD_EMPTY", "low", message, field=item.field))
        if item.status != "empty" and not item.indexed:
            message = (
                f"Apple does not index the {item.label.lower()} for search. Keywords here help conversion, not ranking."
            )
            warnings.append(DensityWarning("FIELD_NOT_INDEXED", "low", message, field=item.field))
    return warnings


def _join_labels(labels: Sequence[str]) -> str:
    """Joins field labels as "A", "A and B" or "A, B and C"."""
    return labels[0] if len(labels) == 1 else f"{', '.join(labels[:-1])} and {labels[-1]}"


def target_warnings(targets: Iterable[TargetStat]) -> list[DensityWarning]:
    warnings: list[DensityWarning] = []
    for target in targets:
        if target.status == "missing":
            message = f'Target keyword "{target.keyword}" does not appear in the text.'
            warnings.append(DensityWarning("TARGET_MISSING", "high", message, keyword=target.keyword))
        elif target.placement == "indexed_words":
            message = (
                f'Target keyword "{target.keyword}" is not written as a phrase in the app name, subtitle or keyword '
                f"field, but its words are in the {_join_labels(target.placement_fields)}. Apple combines words "
                "from these fields for search."
            )
            warnings.append(DensityWarning("TARGET_UNDERUSED", "low", message, keyword=target.keyword))
        elif target.placement == "not_indexed":
            fields = _join_labels(target.placement_fields).lower()
            message = (
                f'Target keyword "{target.keyword}" appears only in the {fields}, which Apple does not index for '
                "search. Add it to the app name, subtitle or keyword field."
            )
            warnings.append(DensityWarning("TARGET_UNDERUSED", "medium", message, keyword=target.keyword))
        elif target.status == "low":
            message = (
                f'Target keyword "{target.keyword}" appears {_times(target.count)} '
                f"({_percent(target.density)}% of words). Aim for {_HEALTHY_RANGE}."
            )
            warnings.append(DensityWarning("TARGET_UNDERUSED", "medium", message, keyword=target.keyword))
    return warnings


def density_warning(flagged: FlaggedPhrase) -> DensityWarning:
    share = f'"{flagged.phrase}" is {_percent(flagged.density)}% of all words ({_times(flagged.count)}).'
    if flagged.level == "stuffing":
        message = f"{share} Above {STUFFING_DENSITY_PERCENT:g}% reads as keyword stuffing, which stores can penalize."
        return DensityWarning("KEYWORD_STUFFING", "high", message, keyword=flagged.phrase)
    message = f"{share} Above {HIGH_DENSITY_PERCENT:g}% starts to look repetitive; {_HEALTHY_RANGE} is safer."
    return DensityWarning("HIGH_DENSITY", "medium", message, keyword=flagged.phrase)


def sort_by_severity(warnings: Iterable[DensityWarning]) -> list[DensityWarning]:
    """High first, then medium, then low; the order inside one severity is kept."""
    return sorted(warnings, key=lambda warning: _SEVERITY_ORDER[warning.severity])
