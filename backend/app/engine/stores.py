"""Store listing fields: order, label, character limit and whether the store indexes them for search."""

from dataclasses import dataclass
from typing import Literal

from app.engine.thresholds import NEAR_LIMIT_RATIO

type Store = Literal["play", "appStore"]
type FieldStatus = Literal["empty", "ok", "near", "over"]

KEYWORD_FIELD = "keywordField"  # App Store keyword field: comma-separated, commas end a phrase


@dataclass(frozen=True, slots=True)
class StoreField:
    key: str
    label: str
    limit: int
    indexed: bool


STORE_NAMES: dict[Store, str] = {"play": "Google Play", "appStore": "App Store"}

STORE_FIELDS: dict[Store, tuple[StoreField, ...]] = {
    "play": (
        StoreField("title", "Title", 30, indexed=True),
        StoreField("shortDescription", "Short description", 80, indexed=True),
        StoreField("fullDescription", "Full description", 4000, indexed=True),
    ),
    "appStore": (
        StoreField("title", "App name", 30, indexed=True),
        StoreField("subtitle", "Subtitle", 30, indexed=True),
        StoreField(KEYWORD_FIELD, "Keyword field", 100, indexed=True),
        # Apple does not index these two for search; they still matter for conversion.
        StoreField("promotionalText", "Promotional text", 170, indexed=False),
        StoreField("fullDescription", "Description", 4000, indexed=False),
    ),
}


def field_keys(store: Store) -> tuple[str, ...]:
    return tuple(spec.key for spec in STORE_FIELDS[store])


def field_status(length: int, limit: int) -> FieldStatus:
    if length == 0:
        return "empty"
    if length > limit:
        return "over"
    if length >= NEAR_LIMIT_RATIO * limit:
        return "near"
    return "ok"
