"""App Store data from Apple's official iTunes Search and Lookup APIs (plan section 6.4)."""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from app.fetchers.base import AppNotFoundError, Screenshots, StoreApp, StoreAppDetails, StoreUnavailableError

logger = logging.getLogger(__name__)

ITUNES_BASE_URL = "https://itunes.apple.com"
ITUNES_TIMEOUT_SECONDS = 8.0
# Retries after the first try, only on network errors and 5xx answers; the waits between tries.
ITUNES_RETRY_BACKOFF_SECONDS = (0.5, 1.5)

type Sleep = Callable[[float], Awaitable[None]]


def create_itunes_client() -> httpx.AsyncClient:
    """Shared client for the iTunes APIs. No connection is opened here."""
    return httpx.AsyncClient(
        base_url=ITUNES_BASE_URL,
        timeout=httpx.Timeout(ITUNES_TIMEOUT_SECONDS),
        headers={"Accept": "application/json"},
        follow_redirects=False,
    )


def canonical_app_store_url(track_view_url: str) -> str:
    """trackViewUrl without its tracking query ("?uo=4")."""
    parts = urlsplit(track_view_url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _rating(value: object) -> float | None:
    return round(float(value), 2) if isinstance(value, int | float) else None


def _count(value: object) -> int | None:
    return int(value) if isinstance(value, int | float) else None


def _urls(value: object) -> tuple[str, ...]:
    return tuple(item for item in value if isinstance(item, str) and item) if isinstance(value, list) else ()


def _is_app(item: Mapping[str, Any]) -> bool:
    return item.get("wrapperType") == "software" and isinstance(item.get("trackId"), int)


def _summary_fields(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "store": "appStore",
        "app_id": str(item["trackId"]),
        "title": str(item.get("trackName") or ""),
        "developer": str(item.get("artistName") or item.get("sellerName") or ""),
        "icon_url": str(item.get("artworkUrl512") or item.get("artworkUrl100") or item.get("artworkUrl60") or ""),
        "rating": _rating(item.get("averageUserRating")),
        "rating_count": _count(item.get("userRatingCount")),
        "url": canonical_app_store_url(str(item.get("trackViewUrl") or "")),
    }


def parse_search(payload: Mapping[str, Any]) -> list[StoreApp]:
    return [StoreApp(**_summary_fields(item)) for item in payload.get("results") or [] if _is_app(item)]


def parse_lookup(payload: Mapping[str, Any], *, country: str) -> StoreAppDetails:
    apps = [item for item in payload.get("results") or [] if _is_app(item)]
    if not apps:
        raise AppNotFoundError
    item = apps[0]
    return StoreAppDetails(
        **_summary_fields(item),
        country=country,
        screenshots=Screenshots(iphone=_urls(item.get("screenshotUrls")), ipad=_urls(item.get("ipadScreenshotUrls"))),
        short_description=None,  # the subtitle is not in the iTunes API
        description=item.get("description") or None,
        genre=item.get("primaryGenreName") or None,
    )


class ItunesAppStoreFetcher:
    """AppStoreFetcher on the iTunes Search / Lookup APIs. `lang` is accepted for the shared interface: the
    storefront (country) decides the listing language on the App Store."""

    def __init__(self, client: httpx.AsyncClient, *, sleep: Sleep = asyncio.sleep) -> None:
        self._client = client
        self._sleep = sleep

    async def _get_json(self, path: str, params: Mapping[str, str | int]) -> Mapping[str, Any]:
        last_error: str = ""
        for attempt in range(len(ITUNES_RETRY_BACKOFF_SECONDS) + 1):
            if attempt:
                await self._sleep(ITUNES_RETRY_BACKOFF_SECONDS[attempt - 1])
            try:
                response = await self._client.get(path, params=params)
            except httpx.TransportError as exc:  # connect / read errors and timeouts
                last_error = type(exc).__name__
                continue
            if response.status_code >= 500:
                last_error = f"HTTP {response.status_code}"
                continue
            if response.status_code != 200:
                logger.warning("iTunes %s answered HTTP %s", path, response.status_code)
                raise StoreUnavailableError(f"HTTP {response.status_code}")
            try:
                payload = response.json()
            except ValueError as exc:
                raise StoreUnavailableError("invalid JSON") from exc
            if not isinstance(payload, dict):
                raise StoreUnavailableError("unexpected JSON")
            return payload
        logger.warning("iTunes %s failed after retries: %s", path, last_error)
        raise StoreUnavailableError(last_error)

    async def search(self, term: str, *, country: str, lang: str, limit: int) -> list[StoreApp]:
        payload = await self._get_json(
            "/search", {"term": term, "country": country, "entity": "software", "limit": limit}
        )
        return parse_search(payload)[:limit]

    async def lookup_id(self, app_id: str, *, country: str, lang: str) -> StoreAppDetails:
        payload = await self._get_json("/lookup", {"id": app_id, "country": country, "entity": "software"})
        return parse_lookup(payload, country=country)

    async def lookup_bundle_id(self, bundle_id: str, *, country: str, lang: str) -> StoreAppDetails:
        payload = await self._get_json("/lookup", {"bundleId": bundle_id, "country": country, "entity": "software"})
        return parse_lookup(payload, country=country)
