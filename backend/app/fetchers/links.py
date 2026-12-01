"""Parse what a user pastes into an app reference: a store link, a numeric App Store ID, or a bundle / package ID.

No URL is ever fetched (no SSRF): only the app ID (and a country) is taken from an accepted link, and the
fetchers build their own requests to fixed hosts.
"""

import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import parse_qs, urlsplit

from app.fetchers.base import StoreName
from app.fetchers.countries import normalize_country

type RefKind = Literal["id", "bundleId", "package"]

APPLE_HOSTS = frozenset({"apps.apple.com", "itunes.apple.com"})
PLAY_HOST = "play.google.com"
PLAY_DETAILS_PATH = "/store/apps/details"
MAX_APP_ID_DIGITS = 12
MAX_PACKAGE_CHARS = 255

# /{cc}/app/{slug}/id{digits} and /app/id{digits}; the country and the slug are each optional.
_APPLE_PATH = re.compile(rf"^/(?:(?P<cc>[a-z]{{2}})/)?app/(?:[^/]+/)?id(?P<id>\d{{1,{MAX_APP_ID_DIGITS}}})/?$", re.I)
_NUMERIC_ID = re.compile(rf"^(?:id)?(?P<id>\d{{1,{MAX_APP_ID_DIGITS}}})$", re.I)
# Android package: dot-separated Java identifiers, at least two parts (developer.android.com, applicationId).
_PACKAGE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)+$")
# iOS bundle ID: reverse-DNS, letters, digits, hyphens and dots (CFBundleIdentifier), at least two parts.
_BUNDLE_ID = re.compile(r"^[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True, slots=True)
class AppReference:
    store: StoreName
    kind: RefKind  # "id": App Store trackId; "bundleId": iOS bundle ID; "package": Android package name
    value: str
    country: str | None = None  # from the link ("/gb/" or "gl=gb"); wins over the request's country


class AppInputError(ValueError):
    """The input is not something we accept. `type` is the 422 details[].type."""

    def __init__(self, type_: str, message: str) -> None:
        super().__init__(message)
        self.type = type_
        self.message = message


UNSUPPORTED_LINK_MESSAGE = "Paste an App Store link (apps.apple.com) or a Google Play link (play.google.com)"


def _unsupported_link() -> AppInputError:
    return AppInputError("unsupported_link", UNSUPPORTED_LINK_MESSAGE)


def looks_like_url(text: str) -> bool:
    """Anything with a path, a query or a scheme is treated as a link; a bare "com.example.app" is an ID."""
    return any(marker in text for marker in ("/", "?", "://", "#"))


def _parse_url(text: str) -> AppReference:
    raw = text if "://" in text else f"https://{text}"
    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError as exc:  # a malformed port or an invalid IPv6 literal
        raise _unsupported_link() from exc
    host = (parts.hostname or "").lower()
    # Userinfo or an explicit port never appear in a real store link; refusing them keeps "host" honest.
    if parts.scheme.lower() not in {"https", "http"} or parts.username is not None or port is not None:
        raise _unsupported_link()

    if host in APPLE_HOSTS:
        match = _APPLE_PATH.match(parts.path)
        if match is None:
            raise _unsupported_link()
        country = normalize_country(match["cc"]) if match["cc"] else None
        return AppReference("appStore", "id", match["id"], country)

    if host == PLAY_HOST:
        if parts.path.rstrip("/") != PLAY_DETAILS_PATH:
            raise _unsupported_link()
        query = parse_qs(parts.query)
        package = (query.get("id") or [""])[0].strip()
        if not _is_package(package):
            raise _unsupported_link()
        gl = (query.get("gl") or [""])[0]
        return AppReference("play", "package", package, normalize_country(gl) if gl else None)

    raise _unsupported_link()


def _is_package(value: str) -> bool:
    return len(value) <= MAX_PACKAGE_CHARS and _PACKAGE.match(value) is not None


def parse_app_input(text: str, store: StoreName | None) -> AppReference:
    """App reference for a pasted link or ID. A link names its own store (and maybe country), which win over
    `store`; a bare ID needs `store`. Raises AppInputError with the 422 type."""
    value = text.strip()
    if looks_like_url(value):
        return _parse_url(value)
    if store is None:
        raise AppInputError("store_required", "store is required when the input is an ID, not a link")
    if store == "appStore":
        numeric = _NUMERIC_ID.match(value)
        if numeric is not None:
            return AppReference("appStore", "id", numeric["id"])
        if len(value) <= MAX_PACKAGE_CHARS and _BUNDLE_ID.match(value):
            return AppReference("appStore", "bundleId", value)
    elif _is_package(value):
        return AppReference("play", "package", value)
    raise AppInputError(
        "invalid_app_id",
        "Not an app link or ID: paste a store link, an App Store ID, or a bundle / package ID",
    )


def is_valid_app_id(store: StoreName, app_id: str) -> bool:
    """The appId shape an AppSummary carries: App Store digits, or a Play package name."""
    if store == "appStore":
        return app_id.isascii() and app_id.isdigit() and len(app_id) <= MAX_APP_ID_DIGITS
    return _is_package(app_id)
