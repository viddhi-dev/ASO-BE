"""Store fetchers on recorded responses (tests/store_fixtures.py): parsing, retries and error mapping. No network."""

import json
import ssl
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from google_play_scraper.exceptions import ExtraHTTPError, NotFoundError
from google_play_scraper.utils import request as scraper_request

from app.fetchers import play_scraper
from app.fetchers.app_store import (
    ITUNES_BASE_URL,
    ITUNES_RETRY_BACKOFF_SECONDS,
    ItunesAppStoreFetcher,
    canonical_app_store_url,
)
from app.fetchers.base import AppNotFoundError, StoreUnavailableError
from app.fetchers.play_scraper import (
    PLAY_SOCKET_TIMEOUT_SECONDS,
    parse_app_datasets,
    parse_search_datasets,
    phone_screenshots,
)
from app.fetchers.play_store import PLAY_CALL_TIMEOUT_SECONDS, ScraperPlayStoreFetcher, parse_app, parse_search
from tests.store_fixtures import CALM_ID, CALM_PACKAGE, load

type Handler = Callable[[httpx.Request], httpx.Response]


def _itunes(handler: Handler) -> tuple[ItunesAppStoreFetcher, list[float]]:
    sleeps: list[float] = []

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)

    client = httpx.AsyncClient(base_url=ITUNES_BASE_URL, transport=httpx.MockTransport(handler))
    return ItunesAppStoreFetcher(client, sleep=sleep), sleeps


def _json(name: str) -> Handler:
    return lambda request: httpx.Response(200, json=load(name))


# --- App Store -------------------------------------------------------------------------------------------


async def test_itunes_search_parses_recorded_results() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=load("itunes_search_calm_us.json"))

    fetcher, _ = _itunes(handler)
    apps = await fetcher.search("calm", country="us", lang="en", limit=3)

    assert [app.app_id for app in apps] == ["571800810", "1669369516", "6714481749"]
    first = apps[0]
    assert (first.store, first.title, first.developer) == ("appStore", "Calm", "Calm.com")
    assert first.url == "https://apps.apple.com/us/app/calm/id571800810"  # tracking query removed
    assert first.icon_url.startswith("https://is1-ssl.mzstatic.com/")
    assert first.icon_url.endswith("512x512bb.jpg")
    assert isinstance(first.rating, float)
    assert 0 < first.rating <= 5
    assert isinstance(first.rating_count, int)
    assert first.rating_count > 0
    params = dict(seen[0].url.params)
    assert params == {"term": "calm", "country": "us", "entity": "software", "limit": "3"}
    assert seen[0].url.host == "itunes.apple.com"


async def test_itunes_lookup_by_id_has_screenshots_per_device() -> None:
    fetcher, _ = _itunes(_json("itunes_lookup_id_571800810_gb.json"))

    details = await fetcher.lookup_id(CALM_ID, country="gb", lang="en")

    assert details.app_id == CALM_ID
    assert details.country == "gb"
    assert details.genre == "Health & Fitness"
    assert details.short_description is None  # the subtitle is not in the iTunes API
    assert details.description
    assert "Calm" in details.description
    assert len(details.screenshots.iphone) == 6
    assert len(details.screenshots.ipad) == 6
    assert details.screenshots.android == ()
    assert all(url.startswith("https://") and "mzstatic.com" in url for url in details.screenshots.iphone)


async def test_itunes_lookup_by_bundle_id_sends_bundle_id() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=load("itunes_lookup_bundle_com.calm.calmapp_us.json"))

    fetcher, _ = _itunes(handler)
    details = await fetcher.lookup_bundle_id("com.calm.calmapp", country="us", lang="en")

    assert details.app_id == CALM_ID
    assert seen[0].url.params["bundleId"] == "com.calm.calmapp"


async def test_itunes_lookup_without_results_is_not_found() -> None:
    fetcher, _ = _itunes(_json("itunes_lookup_not_found.json"))

    with pytest.raises(AppNotFoundError):
        await fetcher.lookup_id("1", country="us", lang="en")


async def test_itunes_retries_5xx_and_network_errors_then_succeeds() -> None:
    answers: list[Any] = [httpx.ConnectError("refused"), httpx.Response(503)]

    def handler(request: httpx.Request) -> httpx.Response:
        if answers:
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        return httpx.Response(200, json=load("itunes_search_calm_us.json"))

    fetcher, sleeps = _itunes(handler)
    apps = await fetcher.search("calm", country="us", lang="en", limit=1)

    assert len(apps) == 1
    assert sleeps == list(ITUNES_RETRY_BACKOFF_SECONDS)


async def test_itunes_gives_up_after_two_retries() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ReadTimeout("slow")

    fetcher, _ = _itunes(handler)

    with pytest.raises(StoreUnavailableError):
        await fetcher.search("calm", country="us", lang="en", limit=1)
    assert len(calls) == 3


@pytest.mark.parametrize(
    "response",
    [httpx.Response(403), httpx.Response(200, text="<html>"), httpx.Response(200, json=[1, 2])],
)
async def test_itunes_4xx_and_bad_bodies_fail_at_once(response: httpx.Response) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return response

    fetcher, _ = _itunes(handler)

    with pytest.raises(StoreUnavailableError):
        await fetcher.search("calm", country="us", lang="en", limit=1)
    assert len(calls) == 1


def test_canonical_url_drops_the_query() -> None:
    assert canonical_app_store_url("https://apps.apple.com/us/app/calm/id571800810?uo=4") == (
        "https://apps.apple.com/us/app/calm/id571800810"
    )


# --- Google Play -----------------------------------------------------------------------------------------


def test_play_search_parse_restores_the_top_result_package() -> None:
    # The library's own search() returns the top result with "appId": None (checked live 2026-11-18).
    results = parse_search_datasets(load("play_search_calm_us_ds4.json"), n_hits=10)

    ids = [item["appId"] for item in results]
    assert ids[0] == CALM_PACKAGE
    assert len(ids) == 10
    assert len(set(ids)) == 10
    apps = parse_search(results)
    assert apps[0].title == "Calm - Sleep, Meditate, Relax"
    assert apps[0].url == "https://play.google.com/store/apps/details?id=com.calm.android"
    assert apps[0].rating_count is None  # search results carry no rating count
    assert all(app.icon_url.startswith("https://play-lh.googleusercontent.com/") for app in apps)


def test_play_search_finds_the_top_card_in_a_later_section() -> None:
    # Recorded 2026-11-19 for "duolingo" in de: sections[0] is empty, the top card sits in sections[1] and the list
    # in sections[2] holds only two "more by this developer" apps.
    results = parse_search_datasets(load("play_search_duolingo_de_ds4.json"), n_hits=10)

    assert [item["appId"] for item in results] == ["com.duolingo", "com.duolingo.literacy", "com.duolingo.detmobile"]


def test_play_search_respects_n_hits() -> None:
    assert len(parse_search_datasets(load("play_search_calm_us_ds4.json"), n_hits=3)) == 3


def test_play_search_page_without_dataset_raises() -> None:
    with pytest.raises(ValueError, match="no result dataset"):
        parse_search_datasets({}, n_hits=3)


def test_play_app_parse() -> None:
    details = parse_app({**load("play_app_com.calm.android_us.json"), "appId": CALM_PACKAGE}, country="us")

    assert details.store == "play"
    assert details.title == "Calm - Sleep, Meditate, Relax"
    assert details.short_description  # Play's short description ("summary")
    assert details.rating_count
    assert details.rating_count > 100_000
    assert len(details.screenshots.android) > 10
    assert details.screenshots.iphone == ()
    assert details.url == "https://play.google.com/store/apps/details?id=com.calm.android"


def test_play_phone_screenshots_drop_tablet_sets_and_repeats() -> None:
    # Recorded 2026-11-19 (com.spotify.music, us): 8 phone entries [1920, 1080], then tablet [2048, 2732] sets with
    # repeats, [1080, 1920], [840, 840] and Chromebook sizes: 40 entries in all.
    entries = load("play_screenshots_com.spotify.music_us.json")

    urls = phone_screenshots(entries)

    assert len(entries) == 40
    assert urls is not None
    assert len(urls) == 8
    assert urls == [entry[3][2] for entry in entries[:8]]


def test_play_phone_screenshots_keep_order_without_repeats() -> None:
    def entry(size: list[int], url: str) -> list[object]:
        return [None, 2, size, [None, None, url]]

    phone, tablet = [1920, 1080], [2048, 2732]
    entries = [entry(phone, "a"), entry(phone, "b"), entry(phone, "a"), entry(tablet, "c"), entry(phone, "d")]

    assert phone_screenshots(entries) == ["a", "b"]
    assert phone_screenshots([]) == []
    assert phone_screenshots(None) is None
    assert phone_screenshots([[None, 2, phone, [None, None, None]]]) is None  # unknown shape: keep the library's list


def test_play_app_datasets_use_the_phone_set() -> None:
    entries = load("play_screenshots_com.spotify.music_us.json")
    # The shape of ds:5 down to [1][2][78][0], the only part this test needs.
    datasets: dict[str, object] = {"ds:5": [None, [None, None, [None] * 78 + [[entries]]]]}

    result = parse_app_datasets(datasets, app_id="com.spotify.music")

    assert result["appId"] == "com.spotify.music"
    assert result["screenshots"] == [entry[3][2] for entry in entries[:8]]


def test_play_app_parse_drops_repeated_screenshots() -> None:
    item = {**load("play_app_com.calm.android_us.json"), "appId": CALM_PACKAGE, "screenshots": ["u1", "u2", "u1"]}

    assert parse_app(item, country="us").screenshots.android == ("u1", "u2")


def test_play_zero_rating_means_no_rating() -> None:
    item = {**load("play_app_com.calm.android_us.json"), "appId": CALM_PACKAGE, "score": 0, "ratings": None}

    details = parse_app(item, country="us")

    assert details.rating is None
    assert details.rating_count is None


async def test_play_fetcher_runs_the_scraper_with_the_arguments() -> None:
    calls: list[tuple[Any, ...]] = []

    def search_fn(term: str, **kwargs: Any) -> list[dict[str, Any]]:
        calls.append((term, kwargs))
        return parse_search_datasets(load("play_search_calm_us_ds4.json"), n_hits=kwargs["n_hits"])

    def app_fn(package: str, **kwargs: Any) -> dict[str, Any]:
        calls.append((package, kwargs))
        return load("play_app_com.calm.android_us.json")

    fetcher = ScraperPlayStoreFetcher(search_fn=search_fn, app_fn=app_fn)

    apps = await fetcher.search("calm", country="gb", lang="en", limit=4)
    details = await fetcher.app(CALM_PACKAGE, country="gb", lang="de")

    assert len(apps) == 4
    assert details.app_id == CALM_PACKAGE
    assert details.country == "gb"
    assert calls == [
        ("calm", {"n_hits": 4, "lang": "en", "country": "gb"}),
        (CALM_PACKAGE, {"lang": "de", "country": "gb"}),
    ]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (NotFoundError("App not found(404)."), AppNotFoundError),
        (ExtraHTTPError("Status code 503"), StoreUnavailableError),
        (KeyError("ds:5"), StoreUnavailableError),  # Google changed the page
        (json.JSONDecodeError("bad", "x", 0), StoreUnavailableError),
    ],
)
async def test_play_errors_map_to_store_errors(error: Exception, expected: type[Exception]) -> None:
    def app_fn(package: str, **kwargs: Any) -> dict[str, Any]:
        raise error

    with pytest.raises(expected):
        await ScraperPlayStoreFetcher(app_fn=app_fn).app(CALM_PACKAGE, country="us", lang="en")


async def test_play_empty_page_is_not_found() -> None:
    fetcher = ScraperPlayStoreFetcher(app_fn=lambda package, **kwargs: {"title": None})

    with pytest.raises(AppNotFoundError):
        await fetcher.app(CALM_PACKAGE, country="us", lang="en")


async def test_play_slow_call_is_unavailable() -> None:
    import threading

    release = threading.Event()

    def slow(term: str, **kwargs: Any) -> list[dict[str, Any]]:
        release.wait(5)
        return []

    fetcher = ScraperPlayStoreFetcher(search_fn=slow, timeout_seconds=0.05)
    try:
        with pytest.raises(StoreUnavailableError):
            await fetcher.search("calm", country="us", lang="en", limit=3)
    finally:
        release.set()


def test_scraper_keeps_tls_checks_and_gets_a_socket_timeout() -> None:
    # google-play-scraper turns certificate checks off process-wide when imported; play_scraper undoes it.
    assert ssl._create_default_https_context is ssl.create_default_context
    opener = scraper_request.urlopen
    assert opener.keywords["timeout"] == PLAY_SOCKET_TIMEOUT_SECONDS  # type: ignore[attr-defined]  # a partial
    assert opener.keywords["context"].verify_mode == ssl.CERT_REQUIRED  # type: ignore[attr-defined]
    assert play_scraper.scrape_app.__module__ == "app.fetchers.play_scraper"
    # Two scraper requests (page + fallback) end before the asyncio timeout gives up on the thread.
    assert 2 * PLAY_SOCKET_TIMEOUT_SECONDS < PLAY_CALL_TIMEOUT_SECONDS
