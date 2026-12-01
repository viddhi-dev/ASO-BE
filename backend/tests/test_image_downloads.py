"""Store screenshot downloads: the SSRF guard (hosts, scheme, IP literals, redirects) and the size cap."""

import asyncio
from collections.abc import Callable

import httpx
import pytest

from app.fetchers import images
from app.fetchers.images import (
    MAX_REDIRECTS,
    ImageDownloadError,
    StoreImageDownloader,
    is_allowed_image_url,
)

APPLE = "https://is1-ssl.mzstatic.com/image/thumb/P/v4/a.png/4000x4000bb.png"
GOOGLE = "https://play-lh.googleusercontent.com/abc=w4000-h4000"


def _downloader(
    handler: Callable[[httpx.Request], httpx.Response], max_bytes: int = 1000
) -> tuple[StoreImageDownloader, list[str]]:
    seen: list[str] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return handler(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(record), follow_redirects=False)
    return StoreImageDownloader(client, max_bytes=max_bytes), seen


@pytest.mark.parametrize("url", [APPLE, GOOGLE, "https://is5-ssl.mzstatic.com/x.jpg", "https://IS1-SSL.MZSTATIC.COM/x"])
def test_allowed_hosts(url: str) -> None:
    assert is_allowed_image_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://is1-ssl.mzstatic.com/x.png",  # not https
        "https://mzstatic.com/x.png",  # the bare domain is not an image host
        "https://evilmzstatic.com/x.png",
        "https://is1-ssl.mzstatic.com.evil.example/x.png",
        "https://play-lh.googleusercontent.com.evil.example/x",
        "https://lh3.googleusercontent.com/x",
        "https://example.com/x.png",
        "https://169.254.169.254/latest/meta-data/",
        "https://127.0.0.1/x.png",
        "https://[::1]/x.png",
        "https://user:pass@is1-ssl.mzstatic.com/x.png",
        "https://is1-ssl.mzstatic.com:8443/x.png",
        "https://is1-ssl.mzstatic.com:bad/x.png",
        "file:///etc/passwd",
        "",
    ],
)
def test_blocked_urls(url: str) -> None:
    assert not is_allowed_image_url(url)


async def test_download_returns_the_bytes() -> None:
    downloader, seen = _downloader(lambda request: httpx.Response(200, content=b"img"))

    assert await downloader.download(APPLE) == b"img"
    assert seen == [APPLE]


async def test_blocked_url_is_never_requested() -> None:
    downloader, seen = _downloader(lambda request: httpx.Response(200, content=b"img"))

    with pytest.raises(ImageDownloadError) as caught:
        await downloader.download("https://169.254.169.254/latest/meta-data/")

    assert caught.value.code == "DOWNLOAD_BLOCKED"
    assert seen == []


async def test_redirect_to_another_store_host_is_followed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "is1-ssl.mzstatic.com":
            return httpx.Response(302, headers={"location": "https://is2-ssl.mzstatic.com/moved.png"})
        return httpx.Response(200, content=b"moved")

    downloader, seen = _downloader(handler)

    assert await downloader.download(APPLE) == b"moved"
    assert seen == [APPLE, "https://is2-ssl.mzstatic.com/moved.png"]


@pytest.mark.parametrize(
    "location",
    ["https://evil.example/x.png", "http://is1-ssl.mzstatic.com/x.png", "https://10.0.0.5/x", "//evil.example/x"],
)
async def test_redirect_off_the_allow_list_is_blocked(location: str) -> None:
    downloader, seen = _downloader(lambda request: httpx.Response(301, headers={"location": location}))

    with pytest.raises(ImageDownloadError) as caught:
        await downloader.download(APPLE)

    assert caught.value.code == "DOWNLOAD_BLOCKED"
    assert seen == [APPLE]  # the redirect target was never requested


async def test_redirect_loops_stop() -> None:
    downloader, seen = _downloader(lambda request: httpx.Response(302, headers={"location": APPLE}))

    with pytest.raises(ImageDownloadError) as caught:
        await downloader.download(APPLE)

    assert caught.value.code == "DOWNLOAD_FAILED"
    assert len(seen) == MAX_REDIRECTS + 1


async def test_declared_size_over_the_cap_is_refused() -> None:
    downloader, _ = _downloader(lambda request: httpx.Response(200, headers={"content-length": "5000"}, content=b""))

    with pytest.raises(ImageDownloadError) as caught:
        await downloader.download(APPLE)

    assert caught.value.code == "IMAGE_TOO_LARGE"


async def test_streamed_size_over_the_cap_is_refused() -> None:
    def chunks() -> httpx.SyncByteStream:
        return httpx.ByteStream(b"x" * 1001)

    downloader, _ = _downloader(lambda request: httpx.Response(200, stream=chunks()))

    with pytest.raises(ImageDownloadError) as caught:
        await downloader.download(APPLE)

    assert caught.value.code == "IMAGE_TOO_LARGE"


@pytest.mark.parametrize("status", [404, 500])
async def test_error_status_fails(status: int) -> None:
    downloader, _ = _downloader(lambda request: httpx.Response(status))

    with pytest.raises(ImageDownloadError) as caught:
        await downloader.download(GOOGLE)

    assert caught.value.code == "DOWNLOAD_FAILED"


async def test_slow_download_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, content=b"late")

    monkeypatch.setattr(images, "DOWNLOAD_TIMEOUT_SECONDS", 0.05)
    client = httpx.AsyncClient(transport=httpx.MockTransport(slow))

    with pytest.raises(ImageDownloadError) as caught:
        await StoreImageDownloader(client).download(APPLE)

    assert caught.value.code == "DOWNLOAD_FAILED"


async def test_network_errors_fail() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    downloader, _ = _downloader(handler)

    with pytest.raises(ImageDownloadError) as caught:
        await downloader.download(GOOGLE)

    assert caught.value.code == "DOWNLOAD_FAILED"


async def test_timeouts_and_network_errors_are_tried_once_more(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    async def first_slow(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            await asyncio.sleep(5)  # an mzstatic cache miss on a large image
        return httpx.Response(200, content=b"img")

    monkeypatch.setattr(images, "DOWNLOAD_TIMEOUT_SECONDS", 0.05)
    client = httpx.AsyncClient(transport=httpx.MockTransport(first_slow))

    assert await StoreImageDownloader(client).download(APPLE) == b"img"
    assert len(calls) == images.DOWNLOAD_ATTEMPTS == 2

    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    downloader, seen = _downloader(refused)
    with pytest.raises(ImageDownloadError):
        await downloader.download(GOOGLE)
    assert len(seen) == 2


async def test_http_errors_and_blocked_urls_are_not_retried() -> None:
    downloader, seen = _downloader(lambda request: httpx.Response(404))

    with pytest.raises(ImageDownloadError):
        await downloader.download(GOOGLE)

    assert seen == [GOOGLE]


@pytest.mark.parametrize(
    "url",
    [
        "https://xn--mzstatic-.mzstatic.com/a",  # passes the allow list, but is not a valid IDNA label
        "https://is1.mzstatic.com\n/a",  # a control character httpx rejects
    ],
)
async def test_urls_httpx_rejects_are_blocked_not_crashing(url: str) -> None:
    client = httpx.AsyncClient(follow_redirects=False)  # the real transport: httpx parses the URL first
    try:
        with pytest.raises(ImageDownloadError) as caught:
            await StoreImageDownloader(client).download(url)
    finally:
        await client.aclose()

    assert caught.value.code == "DOWNLOAD_BLOCKED"
