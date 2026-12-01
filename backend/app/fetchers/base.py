"""Store-neutral app data (frozen dataclasses), fetcher errors and the two fetcher interfaces."""

from dataclasses import dataclass, field
from typing import Literal, Protocol

type StoreName = Literal["appStore", "play"]
type Device = Literal["iphone", "ipad", "android"]

# Which screenshot devices each store has, in the order the UI lists them (GET /screenshots/config).
STORE_DEVICES: dict[StoreName, tuple[Device, ...]] = {"appStore": ("iphone", "ipad"), "play": ("android",)}

STORE_LABELS: dict[StoreName, str] = {"appStore": "App Store", "play": "Google Play"}


class StoreError(Exception):
    """Base class of the errors a fetcher raises."""


class AppNotFoundError(StoreError):
    """The store has no app with this ID in this country."""


class StoreUnavailableError(StoreError):
    """The store did not answer, answered with an error, or sent data we cannot read."""


@dataclass(frozen=True, slots=True)
class Screenshots:
    iphone: tuple[str, ...] = ()
    ipad: tuple[str, ...] = ()
    android: tuple[str, ...] = ()

    def for_device(self, device: Device) -> tuple[str, ...]:
        return {"iphone": self.iphone, "ipad": self.ipad, "android": self.android}[device]


@dataclass(frozen=True, slots=True)
class StoreApp:
    """One app as a search result shows it."""

    store: StoreName
    app_id: str  # App Store: numeric trackId as a string; Play: package name
    title: str
    developer: str
    icon_url: str
    rating: float | None
    rating_count: int | None
    url: str  # canonical store URL


@dataclass(frozen=True, slots=True)
class StoreAppDetails(StoreApp):
    """One app's listing in one country, with its screenshot URLs per device."""

    country: str = "us"
    screenshots: Screenshots = field(default_factory=Screenshots)
    short_description: str | None = None
    description: str | None = None
    genre: str | None = None

    def summary(self) -> StoreApp:
        return StoreApp(
            self.store,
            self.app_id,
            self.title,
            self.developer,
            self.icon_url,
            self.rating,
            self.rating_count,
            self.url,
        )


class AppStoreFetcher(Protocol):
    """Apple App Store data (iTunes Search and Lookup APIs)."""

    async def search(self, term: str, *, country: str, lang: str, limit: int) -> list[StoreApp]: ...

    async def lookup_id(self, app_id: str, *, country: str, lang: str) -> StoreAppDetails: ...

    async def lookup_bundle_id(self, bundle_id: str, *, country: str, lang: str) -> StoreAppDetails: ...


class PlayStoreFetcher(Protocol):
    """Google Play data. Google has no public API for other apps' listings, so the implementation is swappable
    (plan section 6.4): today google-play-scraper, later a paid API if scraping gets blocked."""

    async def search(self, term: str, *, country: str, lang: str, limit: int) -> list[StoreApp]: ...

    async def app(self, package: str, *, country: str, lang: str) -> StoreAppDetails: ...
