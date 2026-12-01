"""Recorded store responses (tests/fixtures/stores, recorded live once on 2026-11-18) and fake fetchers on them.

Recorded with the iTunes Search / Lookup APIs and google-play-scraper for "Calm" (App Store id 571800810,
bundle com.calm.calmapp; Play com.calm.android). The Play search file holds only the page's "ds:4" dataset,
which is what app/fetchers/play_scraper.py parses.
"""

import json
from functools import cache
from pathlib import Path
from typing import Any

from app.fetchers import app_store, play_store
from app.fetchers.base import AppNotFoundError, StoreApp, StoreAppDetails, StoreUnavailableError
from app.fetchers.play_scraper import parse_search_datasets

FIXTURES = Path(__file__).parent / "fixtures" / "stores"
CALM_ID = "571800810"
CALM_BUNDLE = "com.calm.calmapp"
CALM_PACKAGE = "com.calm.android"
CALM_SUBTITLE = "Sleep, Meditation, Relaxation"  # tests/fixtures/stores/appstore_page_571800810_us.html


@cache
def load(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class FakeAppStore:
    """AppStoreFetcher on the recorded responses. `unavailable` makes every call fail like a store outage."""

    def __init__(self, *, unavailable: bool = False) -> None:
        self.unavailable = unavailable
        self.calls: list[tuple[str, str, str]] = []

    def _check(self, kind: str, value: str, country: str) -> None:
        self.calls.append((kind, value, country))
        if self.unavailable:
            raise StoreUnavailableError("down")

    async def search(self, term: str, *, country: str, lang: str, limit: int) -> list[StoreApp]:
        self._check("search", term, country)
        return app_store.parse_search(load("itunes_search_calm_us.json"))[:limit]

    async def lookup_id(self, app_id: str, *, country: str, lang: str) -> StoreAppDetails:
        self._check("id", app_id, country)
        if app_id != CALM_ID:
            raise AppNotFoundError
        return app_store.parse_lookup(load("itunes_lookup_id_571800810_gb.json"), country=country)

    async def lookup_bundle_id(self, bundle_id: str, *, country: str, lang: str) -> StoreAppDetails:
        self._check("bundleId", bundle_id, country)
        if bundle_id.lower() != CALM_BUNDLE:
            raise AppNotFoundError
        return app_store.parse_lookup(load("itunes_lookup_bundle_com.calm.calmapp_us.json"), country=country)


class FakePlay:
    def __init__(self, *, unavailable: bool = False) -> None:
        self.unavailable = unavailable
        self.calls: list[tuple[str, str, str]] = []

    def _check(self, kind: str, value: str, country: str) -> None:
        self.calls.append((kind, value, country))
        if self.unavailable:
            raise StoreUnavailableError("down")

    async def search(self, term: str, *, country: str, lang: str, limit: int) -> list[StoreApp]:
        self._check("search", term, country)
        return play_store.parse_search(parse_search_datasets(load("play_search_calm_us_ds4.json"), n_hits=limit))

    async def app(self, package: str, *, country: str, lang: str) -> StoreAppDetails:
        self._check("app", package, country)
        if package != CALM_PACKAGE:
            raise AppNotFoundError
        return play_store.parse_app({**load("play_app_com.calm.android_us.json"), "appId": package}, country=country)


class FakeSubtitles:
    """AppStoreSubtitleSource: `subtitles` maps app ID to subtitle ("" for none); unknown IDs and `unavailable`
    give None, like a page that could not be read."""

    def __init__(self, subtitles: dict[str, str] | None = None, *, unavailable: bool = False) -> None:
        self.subtitles = {CALM_ID: CALM_SUBTITLE} if subtitles is None else subtitles
        self.unavailable = unavailable
        self.calls: list[tuple[str, str]] = []

    async def subtitle(self, app_id: str, *, country: str) -> str | None:
        self.calls.append((app_id, country))
        if self.unavailable:
            return None
        return self.subtitles.get(app_id)
