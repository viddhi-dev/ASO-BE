"""Competitor compare: the top apps for one keyword, how they place it, and keyword gaps against your listing."""

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass

from app.audit.listing import listing_fields
from app.engine import analyze
from app.engine.gaps import COMPETITOR_FIELDS, KeywordGap, keyword_gaps
from app.engine.stores import STORE_FIELDS
from app.fetchers.base import AppNotFoundError, StoreApp, StoreAppDetails, StoreError, StoreName
from app.fetchers.links import AppReference
from app.fetchers.service import AppService

logger = logging.getLogger(__name__)

TOP_COMPETITORS = 5
# Search results asked for: enough to fill the top 5 after leaving out your own app.
SEARCH_RESULTS = TOP_COMPETITORS + 1


@dataclass(frozen=True, slots=True)
class Placement:
    field: str
    label: str
    found: bool


@dataclass(frozen=True, slots=True)
class CompetitorResult:
    rank: int
    app: StoreApp
    fields: dict[str, str]  # the short indexed fields
    placement: list[Placement]
    description_count: int
    score: int
    subtitle_found: bool | None


@dataclass(frozen=True, slots=True)
class CompareResult:
    competitors: list[CompetitorResult]
    skipped: int
    gaps: list[KeywordGap]


def _reference(app: StoreApp) -> AppReference:
    kind = "package" if app.store == "play" else "id"
    return AppReference(store=app.store, kind=kind, value=app.app_id, country=None)


async def _listing(
    service: AppService, app: StoreApp, *, country: str, language: str
) -> tuple[StoreAppDetails, dict[str, str], bool | None] | None:
    try:
        details = await service.details(_reference(app), country=country, lang=language)
    except (AppNotFoundError, StoreError) as exc:
        logger.info("Compare: %s %s skipped: %s", app.store, app.app_id, type(exc).__name__)
        return None
    subtitle_found: bool | None = None
    subtitle = None
    if app.store == "appStore":
        subtitle = await service.app_store_subtitle(details.app_id, country=details.country)
        subtitle_found = subtitle is not None
    return details, listing_fields(details, subtitle=subtitle), subtitle_found


def _analyze(
    store: StoreName,
    language: str,
    keyword: str,
    listings: list[tuple[int, StoreApp, dict[str, str], bool | None]],
    yours: Mapping[str, str] | None,
) -> CompareResult:
    labels = {spec.key: spec.label for spec in STORE_FIELDS[store]}
    competitors: list[CompetitorResult] = []
    for rank, app, fields, subtitle_found in listings:
        result = analyze(mode="fields", language=language, store=store, fields=fields, target_keywords=[keyword])
        target = result.targets[0]
        short = {key: fields[key] for key in COMPETITOR_FIELDS[store] if key in fields}
        placement = [Placement(key, labels[key], target.fields.get(key, 0) > 0) for key in COMPETITOR_FIELDS[store]]
        score = result.score.total if result.score else 0
        competitors.append(
            CompetitorResult(
                rank, app, short, placement, target.fields.get("fullDescription", 0), score, subtitle_found
            )
        )
    gaps = keyword_gaps(store, language, [(app.app_id, fields) for _, app, fields, _ in listings], yours)
    return CompareResult(competitors, 0, gaps)


async def compare(
    service: AppService,
    *,
    store: StoreName,
    keyword: str,
    country: str,
    language: str,
    yours: Mapping[str, str] | None = None,
    exclude_app_id: str | None = None,
) -> CompareResult:
    """Raises StoreUnavailableError when the search fails; a competitor whose listing fails is skipped."""
    try:
        found = await service.search(store, keyword, country=country, lang=language, limit=SEARCH_RESULTS)
    except AppNotFoundError:
        found = []
    excluded = exclude_app_id.casefold() if exclude_app_id else None
    # rank is the position in the store search, so it still counts your own app when that is left out.
    top = [(rank, app) for rank, app in enumerate(found, start=1) if app.app_id.casefold() != excluded]
    top = top[:TOP_COMPETITORS]
    loaded = await asyncio.gather(*(_listing(service, app, country=country, language=language) for _, app in top))
    listings = [
        (rank, app, item[1], item[2])
        for (rank, app), item in zip(top, loaded, strict=True)
        if item is not None and item[1]
    ]
    result = await asyncio.to_thread(_analyze, store, language, keyword, listings, yours)
    return CompareResult(result.competitors, len(top) - len(listings), result.gaps)
