"""Competitor screenshot text (plan section 22.6): choose the top apps for a keyword and their first screenshots.

The API does the store calls when the job is created, so the worker only downloads images (as for app jobs).
"""

import asyncio
import logging
from dataclasses import dataclass

from app.audit.compare import SEARCH_RESULTS, TOP_COMPETITORS
from app.fetchers.base import AppNotFoundError, Device, StoreApp, StoreError, StoreName
from app.fetchers.links import AppReference
from app.fetchers.service import AppService
from app.schemas.apps import AppSummary
from app.screenshots.inputs import StoredCompetitorApp, StoredCompetitorJob

logger = logging.getLogger(__name__)

# Screenshots read per competitor: most visitors see only the first three.
SCREENSHOTS_PER_COMPETITOR = 3


@dataclass(frozen=True, slots=True)
class CompetitorJobInput:
    stored: StoredCompetitorJob
    total: int


async def _urls(service: AppService, app: StoreApp, *, country: str, language: str, device: Device) -> list[str]:
    kind = "package" if app.store == "play" else "id"
    try:
        details = await service.details(AppReference(app.store, kind, app.app_id), country=country, lang=language)
    except (AppNotFoundError, StoreError) as exc:
        logger.info("Competitor screenshots: %s %s skipped: %s", app.store, app.app_id, type(exc).__name__)
        return []
    return list(details.screenshots.for_device(device))[:SCREENSHOTS_PER_COMPETITOR]


async def competitor_job_input(
    service: AppService,
    *,
    store: StoreName,
    keyword: str,
    country: str,
    language: str,
    device: Device,
    exclude_app_id: str | None,
) -> CompetitorJobInput:
    """Raises StoreUnavailableError when the search fails. Apps without a listing or screenshots are skipped."""
    try:
        found = await service.search(store, keyword, country=country, lang=language, limit=SEARCH_RESULTS)
    except AppNotFoundError:
        found = []
    excluded = exclude_app_id.casefold() if exclude_app_id else None
    top = [(rank, app) for rank, app in enumerate(found, start=1) if app.app_id.casefold() != excluded][
        :TOP_COMPETITORS
    ]
    urls = await asyncio.gather(
        *(_urls(service, app, country=country, language=language, device=device) for _, app in top)
    )
    apps = [
        StoredCompetitorApp(rank=rank, app=AppSummary.model_validate(app, from_attributes=True), screenshot_urls=shots)
        for (rank, app), shots in zip(top, urls, strict=True)
        if shots
    ]
    stored = StoredCompetitorJob(
        source="competitors",
        keyword=keyword,
        store=store,
        country=country,
        device=device,
        language=language,
        apps=apps,
        skipped=len(top) - len(apps),
    )
    return CompetitorJobInput(stored, sum(len(app.screenshot_urls) for app in apps))
