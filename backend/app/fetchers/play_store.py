"""Google Play data through google-play-scraper, behind the PlayStoreFetcher interface (plan section 6.4).

The scraper is unofficial: it parses Google's web pages and raises whatever a page change causes. Every
failure other than "not found" becomes StoreUnavailableError (502 STORE_UNAVAILABLE), so the UI can suggest
uploading the screenshots instead.
"""

import asyncio
import logging
from collections.abc import Callable, Mapping
from typing import Any

from google_play_scraper.exceptions import NotFoundError

from app.fetchers.base import AppNotFoundError, Screenshots, StoreApp, StoreAppDetails, StoreUnavailableError
from app.fetchers.play_scraper import PLAY_SOCKET_TIMEOUT_SECONDS, scrape_app, scrape_search

logger = logging.getLogger(__name__)

# A to_thread call cannot be cancelled, so the scraper's own socket timeouts (two requests at most) end first.
PLAY_CALL_TIMEOUT_SECONDS = 2 * PLAY_SOCKET_TIMEOUT_SECONDS + 4.0
PLAY_DETAILS_URL = "https://play.google.com/store/apps/details?id={package}"

type SearchFn = Callable[..., list[dict[str, Any]]]
type AppFn = Callable[..., dict[str, Any]]


def canonical_play_url(package: str) -> str:
    return PLAY_DETAILS_URL.format(package=package)


def _rating(value: object) -> float | None:
    # Google shows 0 for an app without ratings; that is "no rating", not a 0-star average.
    return round(float(value), 2) if isinstance(value, int | float) and value > 0 else None


def _count(value: object) -> int | None:
    return int(value) if isinstance(value, int | float) else None


def _text(value: object) -> str | None:
    return (value.strip() or None) if isinstance(value, str) else None


def _summary_fields(item: Mapping[str, Any]) -> dict[str, Any]:
    package = str(item["appId"])
    return {
        "store": "play",
        "app_id": package,
        "title": str(item.get("title") or ""),
        "developer": str(item.get("developer") or ""),
        "icon_url": str(item.get("icon") or ""),
        "rating": _rating(item.get("score")),
        "rating_count": _count(item.get("ratings")),
        "url": canonical_play_url(package),
    }


def parse_search(results: list[dict[str, Any]]) -> list[StoreApp]:
    return [
        StoreApp(**_summary_fields(item))
        for item in results
        if isinstance(item, dict) and isinstance(item.get("appId"), str) and item.get("title")
    ]


def parse_app(item: Mapping[str, Any], *, country: str) -> StoreAppDetails:
    screenshots = item.get("screenshots")
    # dict.fromkeys: repeated URLs dropped, order kept (scrape_app already cuts the list to the phone set).
    urls = (
        tuple(dict.fromkeys(url for url in screenshots if isinstance(url, str) and url))
        if isinstance(screenshots, list)
        else ()
    )
    return StoreAppDetails(
        **_summary_fields(item),
        country=country,
        screenshots=Screenshots(android=urls),
        short_description=_text(item.get("summary")),
        description=_text(item.get("description")),
        genre=_text(item.get("genre")),
    )


class ScraperPlayStoreFetcher:
    """PlayStoreFetcher on google-play-scraper. Its calls are blocking, so each one runs in a thread."""

    def __init__(
        self,
        *,
        search_fn: SearchFn = scrape_search,
        app_fn: AppFn = scrape_app,
        timeout_seconds: float = PLAY_CALL_TIMEOUT_SECONDS,
    ) -> None:
        self._search_fn = search_fn
        self._app_fn = app_fn
        self._timeout = timeout_seconds

    async def _call[T](self, fn: Callable[..., T], *args: object, **kwargs: object) -> T:
        try:
            return await asyncio.wait_for(asyncio.to_thread(fn, *args, **kwargs), timeout=self._timeout)
        except NotFoundError as exc:
            raise AppNotFoundError from exc
        except TimeoutError as exc:
            logger.warning("Google Play call timed out after %.0fs", self._timeout)
            raise StoreUnavailableError("timeout") from exc
        except Exception as exc:  # unofficial scraper: a page change surfaces as an arbitrary exception
            logger.warning("Google Play call failed: %s: %s", type(exc).__name__, exc)
            raise StoreUnavailableError(type(exc).__name__) from exc

    async def search(self, term: str, *, country: str, lang: str, limit: int) -> list[StoreApp]:
        results = await self._call(self._search_fn, term, n_hits=limit, lang=lang, country=country)
        if not isinstance(results, list):
            raise StoreUnavailableError("unexpected search result")
        return parse_search(results)[:limit]

    async def app(self, package: str, *, country: str, lang: str) -> StoreAppDetails:
        item = await self._call(self._app_fn, package, lang=lang, country=country)
        if not isinstance(item, dict) or not item.get("title"):
            raise AppNotFoundError  # the page parsed but holds no app
        return parse_app({**item, "appId": package}, country=country)
