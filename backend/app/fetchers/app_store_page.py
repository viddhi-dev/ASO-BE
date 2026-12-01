"""App Store subtitle from the public listing page (decision 20). The iTunes API has no subtitle field.

The page `https://apps.apple.com/{country}/app/id{id}` embeds its data as JSON in
`<script type="application/json" id="serialized-server-data">`. The app's own subtitle is
`data[0].data.lockup.subtitle`, where `lockup.adamId` is the app ID (checked live 2026-11-19; the page also
lists other apps' subtitles in its shelves, so the ID check matters). Best effort: any failure is None.

Results: a subtitle, "" when the page was read and the app has no subtitle, or None when it is unknown
(the page failed or has a shape we do not know).
"""

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any, Protocol
from urllib.parse import urljoin, urlsplit

import httpx

logger = logging.getLogger(__name__)

APP_STORE_PAGE_HOST = "apps.apple.com"
APP_STORE_PAGE_TIMEOUT_SECONDS = 8.0
# One retry after the first try, on network errors and 5xx answers only.
APP_STORE_PAGE_RETRY_BACKOFF_SECONDS = (0.5,)
# The page is about 1 MB; anything far bigger is not the page we know.
APP_STORE_PAGE_MAX_BYTES = 4 * 1024 * 1024
# apps.apple.com/us/app/id571800810 redirects once to the slug URL (/us/app/calm/id571800810).
APP_STORE_PAGE_MAX_REDIRECTS = 3
# Browsers get the full page; a bare client may get a different one.
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36"
)
_DATA_SCRIPT = re.compile(
    r'<script[^>]*\bid="serialized-server-data"[^>]*>(?P<json>.*?)</script>', re.DOTALL | re.IGNORECASE
)

type Sleep = Callable[[float], Awaitable[None]]


class AppStoreSubtitleSource(Protocol):
    async def subtitle(self, app_id: str, *, country: str) -> str | None:
        """The subtitle, "" for none, or None when it could not be read."""
        ...


def create_app_store_page_client() -> httpx.AsyncClient:
    """Client for apps.apple.com pages. Redirects are followed by hand, so they never leave the host."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(APP_STORE_PAGE_TIMEOUT_SECONDS),
        headers={"User-Agent": _USER_AGENT, "Accept": "text/html", "Accept-Language": "en-US,en;q=0.8"},
        follow_redirects=False,
    )


def page_url(app_id: str, country: str) -> str:
    return f"https://{APP_STORE_PAGE_HOST}/{country}/app/id{app_id}"


def _dig(node: Any, *path: str | int) -> Any:
    for step in path:
        if isinstance(step, int):
            if not isinstance(node, list) or step >= len(node):
                return None
        elif not isinstance(node, dict):
            return None
        node = node[step] if isinstance(step, int) else node.get(step)
    return node


def parse_subtitle(html: str, app_id: str) -> str | None:
    """The app's own subtitle, "" when its listing has none, or None for a page shape we do not know."""
    match = _DATA_SCRIPT.search(html)
    if match is None:
        return None
    try:
        data = json.loads(match.group("json"))
    except ValueError:
        return None
    lockup = _dig(data, "data", 0, "data", "lockup")
    if not isinstance(lockup, dict) or str(lockup.get("adamId")) != app_id:
        return None
    subtitle = lockup.get("subtitle")
    if subtitle is None:
        return ""
    if not isinstance(subtitle, str):
        return None
    return " ".join(subtitle.split())


class AppStorePageSubtitles:
    """AppStoreSubtitleSource on the public listing page."""

    def __init__(self, client: httpx.AsyncClient, *, sleep: Sleep = asyncio.sleep) -> None:
        self._client = client
        self._sleep = sleep

    async def _get_page(self, url: str) -> str | None:
        """The page HTML, following redirects inside apps.apple.com only; None on any other answer."""
        for _ in range(APP_STORE_PAGE_MAX_REDIRECTS + 1):
            async with self._client.stream("GET", url) as response:
                if response.is_redirect:
                    target = urljoin(url, response.headers.get("location", ""))
                    parts = urlsplit(target)
                    if parts.scheme != "https" or parts.hostname != APP_STORE_PAGE_HOST:
                        logger.warning("App Store page redirected off host: %s", parts.hostname)
                        return None
                    url = target
                    continue
                if response.status_code >= 500:
                    raise httpx.TransportError(f"HTTP {response.status_code}")
                if response.status_code != 200:
                    return None
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body += chunk
                    if len(body) > APP_STORE_PAGE_MAX_BYTES:
                        logger.warning("App Store page over %s bytes", APP_STORE_PAGE_MAX_BYTES)
                        return None
                return body.decode(response.encoding or "utf-8", errors="replace")
        return None

    async def subtitle(self, app_id: str, *, country: str) -> str | None:
        url = page_url(app_id, country)
        for attempt in range(len(APP_STORE_PAGE_RETRY_BACKOFF_SECONDS) + 1):
            if attempt:
                await self._sleep(APP_STORE_PAGE_RETRY_BACKOFF_SECONDS[attempt - 1])
            try:
                html = await self._get_page(url)
            except httpx.TransportError as exc:  # network errors, timeouts and the 5xx raised above
                logger.info("App Store page %s failed: %s", app_id, exc or type(exc).__name__)
                continue
            if html is None:
                return None
            subtitle = parse_subtitle(html, app_id)
            if subtitle is None:
                logger.warning("App Store page %s: no subtitle found (page shape changed?)", app_id)
            return subtitle
        return None
