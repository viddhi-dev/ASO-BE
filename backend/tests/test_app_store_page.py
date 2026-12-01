"""App Store subtitle from the listing page (app/fetchers/app_store_page.py), on a saved page and a mock host."""

import json
from pathlib import Path

import httpx
import pytest

from app.fetchers.app_store_page import APP_STORE_PAGE_MAX_BYTES, AppStorePageSubtitles, page_url, parse_subtitle
from tests.store_fixtures import CALM_ID, CALM_SUBTITLE, FIXTURES

PAGE = (FIXTURES / "appstore_page_571800810_us.html").read_text(encoding="utf-8")
PAGE_URL = page_url(CALM_ID, "us")
SLUG_URL = f"https://apps.apple.com/us/app/calm/id{CALM_ID}"


async def _no_sleep(_: float) -> None:
    return None


def _fetcher(handler: httpx.MockTransport) -> AppStorePageSubtitles:
    return AppStorePageSubtitles(httpx.AsyncClient(transport=handler), sleep=_no_sleep)


def test_parse_picks_the_apps_own_subtitle() -> None:
    # The page also lists similar apps with their own subtitles; only lockup with the same adamId counts.
    assert parse_subtitle(PAGE, CALM_ID) == CALM_SUBTITLE


@pytest.mark.parametrize(
    "html",
    [
        "<html></html>",
        '<script id="serialized-server-data">not json</script>',
        '<script id="serialized-server-data">{"data": []}</script>',
        '<script id="serialized-server-data">'
        '{"data": [{"data": {"lockup": {"adamId": "1", "subtitle": "x"}}}]}</script>',
    ],
)
def test_parse_unknown_shapes_are_none(html: str) -> None:
    assert parse_subtitle(html, CALM_ID) is None


def test_parse_app_without_subtitle_is_empty() -> None:
    payload = json.dumps({"data": [{"data": {"lockup": {"adamId": str(CALM_ID)}}}]})
    html = f'<script id="serialized-server-data">{payload}</script>'
    assert parse_subtitle(html, CALM_ID) == ""


async def test_follows_redirect_on_the_same_host() -> None:
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if str(request.url) == PAGE_URL:
            return httpx.Response(301, headers={"location": "/us/app/calm/id571800810"})
        return httpx.Response(200, text=PAGE, headers={"content-type": "text/html; charset=utf-8"})

    assert await _fetcher(httpx.MockTransport(handle)).subtitle(CALM_ID, country="us") == CALM_SUBTITLE
    assert seen == [PAGE_URL, SLUG_URL]


async def test_redirect_off_host_is_refused() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.host == "apps.apple.com":
            return httpx.Response(302, headers={"location": "https://evil.example/page"})
        raise AssertionError("must not leave apps.apple.com")

    assert await _fetcher(httpx.MockTransport(handle)).subtitle(CALM_ID, country="us") is None


async def test_server_error_is_retried_once() -> None:
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503) if calls == 1 else httpx.Response(200, text=PAGE)

    assert await _fetcher(httpx.MockTransport(handle)).subtitle(CALM_ID, country="us") == CALM_SUBTITLE
    assert calls == 2


async def test_network_errors_give_none() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out")

    assert await _fetcher(httpx.MockTransport(handle)).subtitle(CALM_ID, country="us") is None


async def test_not_found_and_huge_pages_give_none() -> None:
    not_found = _fetcher(httpx.MockTransport(lambda request: httpx.Response(404)))
    huge = _fetcher(
        httpx.MockTransport(lambda request: httpx.Response(200, content=b"x" * (APP_STORE_PAGE_MAX_BYTES + 1)))
    )

    assert await not_found.subtitle(CALM_ID, country="us") is None
    assert await huge.subtitle(CALM_ID, country="us") is None


def test_fixture_exists() -> None:
    assert Path(FIXTURES / "appstore_page_571800810_us.html").stat().st_size < 10_000
