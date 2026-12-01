"""Request and response models for /api/v1/apps (store app search and link / ID resolve). camelCase JSON."""

from typing import Annotated

from pydantic import BeforeValidator, Field, StringConstraints
from pydantic_core import PydanticCustomError

from app.engine.languages import SUPPORTED_LANGUAGES
from app.fetchers.base import StoreName
from app.fetchers.countries import DEFAULT_COUNTRY, DEFAULT_LANG, normalize_country
from app.schemas.keyword_density import CamelModel, StrictCamelModel

MIN_QUERY_CHARS = 2
MAX_QUERY_CHARS = 100
DEFAULT_SEARCH_LIMIT = 8
MAX_SEARCH_LIMIT = 10
MAX_INPUT_CHARS = 500
# Longest value echoed back in an error message.
MAX_ECHO_CHARS = 8


def _country(value: object) -> object:
    if not isinstance(value, str):
        return value  # the str type check reports it
    code = normalize_country(value)
    if code is None:
        shown = value.strip()[:MAX_ECHO_CHARS]
        raise PydanticCustomError(
            "country_unsupported", "Not an ISO 3166-1 alpha-2 country code: '{country}'", {"country": shown}
        )
    return code


def _lang(value: object) -> object:
    """A listing language the tools support. A fixed list, not any code: lang is part of the store cache key, so
    free-form values would let a client skip the cache and make the server hit the store for every request."""
    if not isinstance(value, str):
        return value
    code = value.strip().lower()
    if code not in SUPPORTED_LANGUAGES:
        raise PydanticCustomError(
            "lang_unsupported",
            "lang must be one of the supported listing languages: {languages}",
            {"languages": ", ".join(SUPPORTED_LANGUAGES)},
        )
    return code


Country = Annotated[str, BeforeValidator(_country)]
Lang = Annotated[str, BeforeValidator(_lang)]
SearchQuery = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=MIN_QUERY_CHARS, max_length=MAX_QUERY_CHARS)
]


# --- Request ---------------------------------------------------------------------------------------------


class AppSearchQuery(CamelModel):
    """Query string of GET /apps/search."""

    q: SearchQuery
    store: StoreName
    country: Country = DEFAULT_COUNTRY
    lang: Lang = DEFAULT_LANG
    limit: int = Field(default=DEFAULT_SEARCH_LIMIT, ge=1, le=MAX_SEARCH_LIMIT)


class AppResolveRequest(StrictCamelModel):
    input: str = Field(min_length=1, max_length=MAX_INPUT_CHARS, description="Store link, App Store ID or bundle ID")
    store: StoreName | None = Field(default=None, description="Required when input is not a link")
    country: Country = DEFAULT_COUNTRY
    lang: Lang = DEFAULT_LANG


# --- Response --------------------------------------------------------------------------------------------


class AppSummary(CamelModel):
    store: StoreName
    app_id: str = Field(description="App Store: numeric trackId as a string; Play: package name")
    title: str
    developer: str
    icon_url: str
    rating: float | None
    rating_count: int | None
    url: str = Field(description="Canonical store URL")


class AppSearchResponse(CamelModel):
    results: list[AppSummary]


class AppScreenshots(CamelModel):
    iphone: list[str]
    ipad: list[str]
    android: list[str]


class AppDetails(AppSummary):
    country: str
    screenshots: AppScreenshots
    short_description: str | None
    description: str | None
    genre: str | None
