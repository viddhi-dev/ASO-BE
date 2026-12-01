"""App search and resolve: cache first, then the store fetcher; screenshot URLs upgraded to a large size."""

import dataclasses
import hashlib
import logging
import re
from collections.abc import Mapping
from typing import Any

from app.fetchers.app_store_page import AppStoreSubtitleSource
from app.fetchers.base import (
    AppStoreFetcher,
    PlayStoreFetcher,
    Screenshots,
    StoreApp,
    StoreAppDetails,
    StoreName,
)
from app.fetchers.cache import DETAILS_TTL_SECONDS, SEARCH_TTL_SECONDS, SUBTITLE_FAILURE_TTL_SECONDS, JsonCache
from app.fetchers.links import AppReference

logger = logging.getLogger(__name__)

# Search always asks the store for this many results and caches them, so every `limit` shares one entry.
MAX_SEARCH_RESULTS = 10

# The store APIs return small screenshot renditions (App Store 392x696, Play about 512 px). Both image hosts
# render any size inside a bounding box from the original, and never larger than the original, so asking for
# a big box returns the largest real image (checked live, see tests/fixtures/stores/README.md).
SCREENSHOT_BOX_PX = 4000
_MZSTATIC_HOST = re.compile(r"^https://[a-z0-9-]+\.mzstatic\.com/", re.I)
# The last path segment of an mzstatic image: "{w}x{h}bb.png" (also "...bb-60.jpg", "...w.webp").
_MZSTATIC_SIZE = re.compile(r"/\d+x\d+[a-z]*(?:-\d+)?\.(?:png|jpe?g|webp)$", re.I)
# mzstatic renders any extension from the original. The JPEG of an iPad PNG is about 7x smaller (0.5 MB against
# 3.5-5 MB, which often missed the 10 s download budget), and OCR reads it the same at native size.
_MZSTATIC_RENDITION = f"/{SCREENSHOT_BOX_PX}x{SCREENSHOT_BOX_PX}bb.jpg"
_PLAY_HOST = "https://play-lh.googleusercontent.com/"
# Play image options follow the last "=" ("=w526-h296-rw"); a bare URL has none.
_PLAY_OPTIONS = re.compile(r"=[a-z0-9-]*$", re.I)


def upgrade_screenshot_url(url: str) -> str:
    """The URL of the largest rendition the host serves, or the URL unchanged for any other shape."""
    if _MZSTATIC_HOST.match(url):
        return _MZSTATIC_SIZE.sub(_MZSTATIC_RENDITION, url)
    if url.startswith(_PLAY_HOST):
        base = _PLAY_OPTIONS.sub("", url)
        return f"{base}=w{SCREENSHOT_BOX_PX}-h{SCREENSHOT_BOX_PX}"
    return url


def _upgrade(details: StoreAppDetails) -> StoreAppDetails:
    shots = details.screenshots
    upgraded = Screenshots(
        iphone=tuple(upgrade_screenshot_url(url) for url in shots.iphone),
        ipad=tuple(upgrade_screenshot_url(url) for url in shots.ipad),
        android=tuple(upgrade_screenshot_url(url) for url in shots.android),
    )
    return dataclasses.replace(details, screenshots=upgraded)


# --- cache (de)serialization: plain JSON objects, tuples become lists -------------------------------------


def _app_to_json(app: StoreApp) -> dict[str, Any]:
    return dataclasses.asdict(app)


def _app_from_json(data: Mapping[str, Any]) -> StoreApp:
    return StoreApp(**{f.name: data[f.name] for f in dataclasses.fields(StoreApp)})


def _details_from_json(data: Mapping[str, Any]) -> StoreAppDetails:
    values = {f.name: data[f.name] for f in dataclasses.fields(StoreAppDetails)}
    shots = data["screenshots"]
    values["screenshots"] = Screenshots(
        iphone=tuple(shots["iphone"]), ipad=tuple(shots["ipad"]), android=tuple(shots["android"])
    )
    return StoreAppDetails(**values)


def _lang_key(store: StoreName, lang: str) -> str:
    """The iTunes APIs ignore lang (the storefront decides), so App Store entries share one key across languages."""
    return lang if store == "play" else "-"


def _term_key(term: str) -> str:
    # Hashed: a search term is user text and may be long; the key stays short and printable.
    folded = " ".join(term.casefold().split())
    return hashlib.sha256(folded.encode()).hexdigest()[:32]


class AppService:
    def __init__(
        self,
        app_store: AppStoreFetcher,
        play: PlayStoreFetcher,
        cache: JsonCache,
        *,
        subtitles: AppStoreSubtitleSource | None = None,
    ) -> None:
        self._app_store = app_store
        self._play = play
        self._cache = cache
        self._subtitles = subtitles

    async def app_store_subtitle(self, app_id: str, *, country: str) -> str | None:
        """App Store subtitle (decision 20): the text, "" when the app has none, None when it is unknown.

        Only Tool 1 asks for it (a 1 MB page per app), so it is cached apart from the details entry."""
        if self._subtitles is None:
            return None
        key = f"subtitle:{country}:{app_id}"
        cached = await self._cache.get(key)
        if isinstance(cached, dict) and "subtitle" in cached:
            value = cached["subtitle"]
            if value is None or isinstance(value, str):
                return value
        subtitle = await self._subtitles.subtitle(app_id, country=country)
        ttl = DETAILS_TTL_SECONDS if subtitle is not None else SUBTITLE_FAILURE_TTL_SECONDS
        await self._cache.set(key, {"subtitle": subtitle}, ttl_seconds=ttl)
        return subtitle

    async def search(self, store: StoreName, term: str, *, country: str, lang: str, limit: int) -> list[StoreApp]:
        key = f"search:{store}:{country}:{_lang_key(store, lang)}:{_term_key(term)}"
        cached = await self._cache.get(key)
        if isinstance(cached, list):
            try:
                return [_app_from_json(item) for item in cached][:limit]
            except (KeyError, TypeError):
                logger.warning("Store cache entry %r has an old shape; refetching", key)
        fetcher = self._app_store if store == "appStore" else self._play
        apps = await fetcher.search(term, country=country, lang=lang, limit=MAX_SEARCH_RESULTS)
        await self._cache.set(key, [_app_to_json(app) for app in apps], ttl_seconds=SEARCH_TTL_SECONDS)
        return apps[:limit]

    async def details(self, ref: AppReference, *, country: str, lang: str) -> StoreAppDetails:
        """App metadata and screenshot URLs. The link's own country (if any) wins over `country`."""
        country = ref.country or country
        value = ref.value.lower() if ref.kind == "bundleId" else ref.value  # bundle lookups ignore case
        lang_key = _lang_key(ref.store, lang)
        key = f"app:{ref.store}:{country}:{lang_key}:{ref.kind}:{value}"
        cached = await self._cache.get(key)
        if isinstance(cached, dict):
            try:
                return _details_from_json(cached)
            except (KeyError, TypeError):
                logger.warning("Store cache entry %r has an old shape; refetching", key)
        if ref.store == "play":
            details = await self._play.app(ref.value, country=country, lang=lang)
        elif ref.kind == "bundleId":
            details = await self._app_store.lookup_bundle_id(ref.value, country=country, lang=lang)
        else:
            details = await self._app_store.lookup_id(ref.value, country=country, lang=lang)
        details = _upgrade(details)
        payload = _app_to_json(details)
        await self._cache.set(key, payload, ttl_seconds=DETAILS_TTL_SECONDS)
        if ref.kind == "bundleId":  # later lookups by the numeric ID (the job API) hit the same entry
            id_key = f"app:{ref.store}:{country}:{lang_key}:id:{details.app_id}"
            await self._cache.set(id_key, payload, ttl_seconds=DETAILS_TTL_SECONDS)
        return details
