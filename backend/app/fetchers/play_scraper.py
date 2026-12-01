"""Blocking google-play-scraper calls (run them in a thread), with two fixes to the library.

1. On import the library switches off TLS certificate checks for the whole process
   (ssl._create_default_https_context = ssl._create_unverified_context) and calls urlopen without a timeout.
   Both are undone here: its urlopen gets a socket timeout and a verifying TLS context, so a hung Google page
   never pins a thread and no other urllib user in this process loses certificate checks.
2. Its search() drops the package name of the top result (Google moved it; the result came back with
   "appId": None, checked live 2026-11-18), and reads the top result only from the first section (in de, fr
   and at Google puts an empty section first, checked live 2026-11-19). scrape_search() is the same parse on
   the library's own regexes and element specs, the top card from any section, plus the package from its link.
3. Its app() returns every screenshot of the listing: the phone set, then tablet and Chromebook sets, with
   repeats. scrape_app() is the library's parse plus phone_screenshots() on the raw entries, which carry the
   image size.
"""

import functools
import json
import ssl
from collections.abc import Sequence
from typing import Any
from urllib import request as urllib_request
from urllib.parse import parse_qs, quote, urlsplit

from google_play_scraper.constants.element import ElementSpecs
from google_play_scraper.constants.regex import Regex
from google_play_scraper.constants.request import Formats
from google_play_scraper.exceptions import NotFoundError
from google_play_scraper.utils import request as scraper_request

# Socket timeout of each request. A call makes at most two (the country page, then the library's fallback
# page), so the thread is done within 2 x this (see PLAY_CALL_TIMEOUT_SECONDS in play_store.py).
PLAY_SOCKET_TIMEOUT_SECONDS = 8.0

ssl._create_default_https_context = ssl.create_default_context
_TLS_CONTEXT = ssl.create_default_context()
scraper_request.urlopen = functools.partial(  # the module global that the library's _urlopen() calls
    urllib_request.urlopen, timeout=PLAY_SOCKET_TIMEOUT_SECONDS, context=_TLS_CONTEXT
)

# Paths into Google's "ds:4" search dataset (the library's own, plus the top result's details link).
_SECTIONS_PATH = (0, 1)
_TOP_RESULT_PATH = (23, 16)  # inside one section
_RESULT_LIST_PATH = (22, 0)
_TOP_RESULT_LINK_PATH = (2, 41, 0, 2)
# Path into the details page's "ds:5" dataset to the screenshot entries: [_, _, [height, width], [_, _, url]].
_SCREENSHOTS_PATH = (1, 2, 78, 0)
_SCREENSHOT_SIZE_INDEX = 2
_SCREENSHOT_URL_PATH = (3, 2)


def _dig(node: Any, path: Sequence[int]) -> Any:
    for index in path:
        if not isinstance(node, list) or index >= len(node):
            return None
        node = node[index]
    return node


def datasets_from_page(dom: str) -> dict[str, Any]:
    """The page's AF_initDataCallback blocks, keyed "ds:N" (what the library parses)."""
    datasets: dict[str, Any] = {}
    for match in Regex.SCRIPT.findall(dom):
        keys = Regex.KEY.findall(match)
        values = Regex.VALUE.findall(match)
        if keys and values:
            datasets[keys[0]] = json.loads(values[0])
    return datasets


def _package_from_link(link: object) -> str | None:
    if not isinstance(link, str):
        return None
    ids = parse_qs(urlsplit(link).query).get("id")
    return ids[0] if ids else None


def phone_screenshots(entries: object) -> list[str] | None:
    """The phone screenshot URLs of a listing's raw entries, in order and without repeats; None for an unknown shape.

    Google lists the phone set first, then tablet and Chromebook sets (other sizes), and repeats URLs. The phone
    set is the leading run of entries with the first entry's size.
    """
    if not isinstance(entries, list):
        return None
    urls: list[str] = []
    first_size: object = None
    for entry in entries:
        size, url = _dig(entry, (_SCREENSHOT_SIZE_INDEX,)), _dig(entry, _SCREENSHOT_URL_PATH)
        if not isinstance(url, str) or not url:
            return None
        if first_size is None:
            first_size = size
        elif size != first_size:
            break
        if url not in urls:
            urls.append(url)
    return urls


def parse_search_datasets(datasets: dict[str, Any], *, n_hits: int) -> list[dict[str, Any]]:
    """Search results as the library's dicts ("appId", "title", "icon", "score", "developer", ...)."""
    sections = _dig(datasets.get("ds:4"), _SECTIONS_PATH)
    if not isinstance(sections, list):
        raise ValueError("Google Play search page has no result dataset")
    results: list[dict[str, Any]] = []
    top = next((found for section in sections if isinstance(found := _dig(section, _TOP_RESULT_PATH), list)), None)
    if top is not None:
        item = {key: spec.extract_content(top) for key, spec in ElementSpecs.SearchResultOnTop.items()}
        item["appId"] = item.get("appId") or _package_from_link(_dig(top, _TOP_RESULT_LINK_PATH))
        results.append(item)
    listing = next((found for section in sections if isinstance(found := _dig(section, _RESULT_LIST_PATH), list)), [])
    seen = {item["appId"] for item in results}
    for raw in listing:
        if len(results) >= n_hits:
            break
        item = {key: spec.extract_content(raw) for key, spec in ElementSpecs.SearchResult.items()}
        if item.get("appId") not in seen:
            seen.add(item.get("appId"))
            results.append(item)
    return results[:n_hits]


def scrape_search(query: str, *, n_hits: int, lang: str, country: str) -> list[dict[str, Any]]:
    """Blocking: one or two HTTPS requests to play.google.com."""
    encoded = quote(query)
    try:
        dom = scraper_request.get(Formats.Searchresults.build(query=encoded, lang=lang, country=country))
    except NotFoundError:
        dom = scraper_request.get(Formats.Searchresults.fallback_build(query=encoded, lang=lang))
    return parse_search_datasets(datasets_from_page(dom), n_hits=n_hits)


def parse_app_datasets(datasets: dict[str, Any], *, app_id: str) -> dict[str, Any]:
    """App details as the library's dict, with "screenshots" cut to the phone set (see phone_screenshots)."""
    result: dict[str, Any] = {}
    for key, spec in ElementSpecs.Detail.items():
        content = spec.extract_content(datasets)
        result[key] = spec.fallback_value if content is None else content
    phone = phone_screenshots(_dig(datasets.get("ds:5"), _SCREENSHOTS_PATH))
    if phone is not None:
        result["screenshots"] = phone
    result["appId"] = app_id
    return result


def scrape_app(app_id: str, *, lang: str, country: str) -> dict[str, Any]:
    """Blocking: one or two HTTPS requests to play.google.com (the library's app(), see the module docstring)."""
    try:
        dom = scraper_request.get(Formats.Detail.build(app_id=app_id, lang=lang, country=country))
    except NotFoundError:
        dom = scraper_request.get(Formats.Detail.fallback_build(app_id=app_id, lang=lang))
    return parse_app_datasets(datasets_from_page(dom), app_id=app_id)
