"""Download store screenshots for the worker, with an SSRF guard (plan section 8, coding standards section 9).

Screenshot URLs come from the store APIs, but they are still never trusted: only HTTPS on Apple's and
Google's image hosts, no IP literals, userinfo or odd ports, redirects followed by hand and only to those
hosts, at most 10 MiB streamed, 10 s for the whole download. A download that times out or loses its connection is
tried once more (an mzstatic cache miss on a large image can take several seconds).
"""

import asyncio
import logging
from ipaddress import ip_address
from urllib.parse import urljoin, urlsplit

import httpx

from app.storage.images import MAX_IMAGE_BYTES

logger = logging.getLogger(__name__)

DOWNLOAD_TIMEOUT_SECONDS = 10.0
DOWNLOAD_ATTEMPTS = 2  # the first try plus one retry, on a timeout or a network error only
MAX_REDIRECTS = 3
ALLOWED_IMAGE_HOSTS = frozenset({"play-lh.googleusercontent.com"})
ALLOWED_IMAGE_HOST_SUFFIXES = (".mzstatic.com",)  # is1-ssl.mzstatic.com, is2-ssl.mzstatic.com, ...
_HTTPS_PORT = 443


class ImageDownloadError(Exception):
    """`code` is the per-screenshot error code in the report (DOWNLOAD_BLOCKED, DOWNLOAD_FAILED, ...)."""

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable  # a timeout or a network error: worth one more try


def _is_ip_literal(host: str) -> bool:
    try:
        ip_address(host)
    except ValueError:
        return False
    return True


def is_allowed_image_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    if parts.scheme != "https" or parts.username is not None or parts.password is not None:
        return False
    if port not in (None, _HTTPS_PORT) or not host or _is_ip_literal(host):
        return False
    return host in ALLOWED_IMAGE_HOSTS or any(
        host.endswith(suffix) and len(host) > len(suffix) for suffix in ALLOWED_IMAGE_HOST_SUFFIXES
    )


def create_download_client() -> httpx.AsyncClient:
    """Redirects are never followed automatically: each hop is checked against the allow list first."""
    return httpx.AsyncClient(timeout=httpx.Timeout(DOWNLOAD_TIMEOUT_SECONDS), follow_redirects=False)


class StoreImageDownloader:
    def __init__(self, client: httpx.AsyncClient, *, max_bytes: int = MAX_IMAGE_BYTES) -> None:
        self._client = client
        self._max_bytes = max_bytes

    async def download(self, url: str) -> bytes:
        for _ in range(DOWNLOAD_ATTEMPTS - 1):
            try:
                return await self._download_once(url)
            except ImageDownloadError as exc:
                if not exc.retryable:
                    raise
                logger.info("Store image download failed (%s); trying again", exc.message)
        return await self._download_once(url)

    async def _download_once(self, url: str) -> bytes:
        try:
            async with asyncio.timeout(DOWNLOAD_TIMEOUT_SECONDS):
                return await self._follow(url)
        except TimeoutError as exc:
            raise ImageDownloadError(
                "DOWNLOAD_FAILED", "The store image took too long to download", retryable=True
            ) from exc
        except httpx.TransportError as exc:
            raise ImageDownloadError(
                "DOWNLOAD_FAILED", "The store image could not be downloaded", retryable=True
            ) from exc
        except httpx.HTTPError as exc:
            raise ImageDownloadError("DOWNLOAD_FAILED", "The store image could not be downloaded") from exc
        except (httpx.InvalidURL, ValueError) as exc:
            # The allow list passed, but httpx cannot use the URL: an invalid IDNA label ("xn--mzstatic-"), a
            # control character. Never a store URL, so it is blocked like any other host.
            raise ImageDownloadError("DOWNLOAD_BLOCKED", "The image URL is not a valid store image URL") from exc

    async def _follow(self, url: str) -> bytes:
        current = url
        for _ in range(MAX_REDIRECTS + 1):
            if not is_allowed_image_url(current):
                raise ImageDownloadError("DOWNLOAD_BLOCKED", "The image is not on an App Store or Google Play host")
            async with self._client.stream("GET", current) as response:
                if response.is_redirect:
                    current = urljoin(current, response.headers.get("location", ""))
                    continue
                if response.status_code != httpx.codes.OK:
                    raise ImageDownloadError(
                        "DOWNLOAD_FAILED", f"The store answered HTTP {response.status_code} for this image"
                    )
                return await self._read_capped(response)
        raise ImageDownloadError("DOWNLOAD_FAILED", "The store image redirected too many times")

    async def _read_capped(self, response: httpx.Response) -> bytes:
        too_large = ImageDownloadError("IMAGE_TOO_LARGE", f"The store image is larger than {self._max_bytes:,} bytes")
        declared = response.headers.get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > self._max_bytes:
            raise too_large
        chunks: list[bytes] = []
        received = 0
        async for chunk in response.aiter_bytes():
            received += len(chunk)
            if received > self._max_bytes:
                raise too_large
            chunks.append(chunk)
        return b"".join(chunks)
