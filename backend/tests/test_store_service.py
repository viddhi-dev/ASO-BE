"""Store cache (fake Redis) and the search / resolve service: cache keys and TTLs, fail open, URL upgrades."""

import json
import logging

import pytest

from app.fetchers.cache import CACHE_KEY_PREFIX, DETAILS_TTL_SECONDS, SEARCH_TTL_SECONDS, JsonCache
from app.fetchers.links import AppReference
from app.fetchers.service import MAX_SEARCH_RESULTS, SCREENSHOT_BOX_PX, AppService, upgrade_screenshot_url
from tests.fakes import FakeKeyValueRedis
from tests.store_fixtures import CALM_BUNDLE, CALM_ID, CALM_PACKAGE, FakeAppStore, FakePlay


def _service(redis: FakeKeyValueRedis) -> tuple[AppService, FakeAppStore, FakePlay]:
    app_store, play = FakeAppStore(), FakePlay()
    return AppService(app_store, play, JsonCache(redis)), app_store, play  # type: ignore[arg-type]  # fake Redis


# --- cache -----------------------------------------------------------------------------------------------


async def test_cache_round_trip_with_ttl() -> None:
    redis = FakeKeyValueRedis()
    cache = JsonCache(redis)  # type: ignore[arg-type]  # fake Redis

    await cache.set("k", {"a": [1, "ü"]}, ttl_seconds=60)

    assert await cache.get("k") == {"a": [1, "ü"]}
    assert redis.expiry == {f"{CACHE_KEY_PREFIX}:k": 60}
    assert await cache.get("missing") is None


async def test_cache_fails_open(caplog: pytest.LogCaptureFixture) -> None:
    cache = JsonCache(FakeKeyValueRedis(down=True))  # type: ignore[arg-type]  # fake Redis

    with caplog.at_level(logging.WARNING, logger="app.fetchers.cache"):
        await cache.set("k", [1], ttl_seconds=60)
        assert await cache.get("k") is None

    assert "Redis unavailable: ConnectionError" in caplog.text


async def test_cache_ignores_invalid_json() -> None:
    redis = FakeKeyValueRedis()
    redis.values[f"{CACHE_KEY_PREFIX}:k"] = "{not json"

    assert await JsonCache(redis).get("k") is None  # type: ignore[arg-type]  # fake Redis


# --- service ---------------------------------------------------------------------------------------------


async def test_search_is_cached_for_six_hours_across_limits() -> None:
    redis = FakeKeyValueRedis()
    service, app_store, _ = _service(redis)

    first = await service.search("appStore", "Calm", country="us", lang="en", limit=2)
    second = await service.search("appStore", "  calm ", country="us", lang="en", limit=5)

    assert [app.app_id for app in first] == [app.app_id for app in second[:2]]
    assert len(second) == 4  # every app in the recorded search (it holds 4 apps)
    assert app_store.calls == [("search", "Calm", "us")]  # one store call; the cache holds MAX_SEARCH_RESULTS
    [key] = redis.values
    assert key.startswith(f"{CACHE_KEY_PREFIX}:search:appStore:us:-:")
    assert redis.expiry[key] == SEARCH_TTL_SECONDS
    assert MAX_SEARCH_RESULTS == 10


async def test_search_cache_keys_include_store_country_and_play_lang() -> None:
    redis = FakeKeyValueRedis()
    service, app_store, play = _service(redis)

    await service.search("appStore", "calm", country="us", lang="en", limit=3)
    await service.search("appStore", "calm", country="gb", lang="en", limit=3)
    # The iTunes APIs ignore lang: another lang must not skip the cache (one store call per term and country).
    await service.search("appStore", "calm", country="us", lang="de", limit=3)
    await service.search("play", "calm", country="us", lang="en", limit=3)
    await service.search("play", "calm", country="us", lang="de", limit=3)  # Play localises by hl

    assert len(app_store.calls) == 2
    assert len(play.calls) == 2
    assert len(redis.values) == 4


async def test_app_store_details_share_one_entry_across_langs() -> None:
    redis = FakeKeyValueRedis()
    service, app_store, play = _service(redis)

    await service.details(AppReference("appStore", "id", CALM_ID), country="us", lang="en")
    await service.details(AppReference("appStore", "id", CALM_ID), country="us", lang="pt")
    await service.details(AppReference("play", "package", CALM_PACKAGE), country="us", lang="en")
    await service.details(AppReference("play", "package", CALM_PACKAGE), country="us", lang="pt")

    assert len(app_store.calls) == 1
    assert len(play.calls) == 2
    assert f"{CACHE_KEY_PREFIX}:app:play:us:pt:package:{CALM_PACKAGE}" in redis.values


async def test_details_are_cached_for_a_day_and_screenshots_upgraded() -> None:
    redis = FakeKeyValueRedis()
    service, app_store, _ = _service(redis)
    ref = AppReference("appStore", "id", CALM_ID)

    first = await service.details(ref, country="gb", lang="en")
    second = await service.details(ref, country="gb", lang="en")

    assert first == second
    assert app_store.calls == [("id", CALM_ID, "gb")]
    key = f"{CACHE_KEY_PREFIX}:app:appStore:gb:-:id:{CALM_ID}"
    assert redis.expiry[key] == DETAILS_TTL_SECONDS
    assert all(url.endswith(f"/{SCREENSHOT_BOX_PX}x{SCREENSHOT_BOX_PX}bb.jpg") for url in first.screenshots.iphone)
    # iPad PNGs are asked for as JPEG: about 7x smaller, so they download inside the budget.
    assert all(url.endswith(f"/{SCREENSHOT_BOX_PX}x{SCREENSHOT_BOX_PX}bb.jpg") for url in first.screenshots.ipad)


async def test_link_country_wins_over_the_request_country() -> None:
    service, app_store, _ = _service(FakeKeyValueRedis())

    details = await service.details(AppReference("appStore", "id", CALM_ID, "gb"), country="us", lang="en")

    assert details.country == "gb"
    assert app_store.calls == [("id", CALM_ID, "gb")]


async def test_bundle_lookup_also_caches_under_the_numeric_id() -> None:
    redis = FakeKeyValueRedis()
    service, app_store, _ = _service(redis)

    await service.details(AppReference("appStore", "bundleId", "COM.Calm.CalmApp"), country="us", lang="en")
    by_id = await service.details(AppReference("appStore", "id", CALM_ID), country="us", lang="en")

    assert by_id.app_id == CALM_ID
    assert app_store.calls == [("bundleId", "COM.Calm.CalmApp", "us")]
    assert f"{CACHE_KEY_PREFIX}:app:appStore:us:-:bundleId:{CALM_BUNDLE}" in redis.values


async def test_play_details_upgrade_play_image_urls() -> None:
    service, _, play = _service(FakeKeyValueRedis())

    details = await service.details(AppReference("play", "package", CALM_PACKAGE), country="us", lang="en")

    assert play.calls == [("app", CALM_PACKAGE, "us")]
    assert all(url.endswith(f"=w{SCREENSHOT_BOX_PX}-h{SCREENSHOT_BOX_PX}") for url in details.screenshots.android)


async def test_old_cache_shape_is_refetched() -> None:
    redis = FakeKeyValueRedis()
    service, app_store, _ = _service(redis)
    redis.values[f"{CACHE_KEY_PREFIX}:app:appStore:us:-:id:{CALM_ID}"] = json.dumps({"title": "old"})

    details = await service.details(AppReference("appStore", "id", CALM_ID), country="us", lang="en")

    assert details.app_id == CALM_ID
    assert len(app_store.calls) == 1


async def test_redis_down_still_answers_from_the_store() -> None:
    service, app_store, _ = _service(FakeKeyValueRedis(down=True))

    apps = await service.search("appStore", "calm", country="us", lang="en", limit=1)

    assert len(apps) == 1
    assert len(app_store.calls) == 1


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "https://is1-ssl.mzstatic.com/image/thumb/P/v4/a/b.png/392x696bb.png",
            f"https://is1-ssl.mzstatic.com/image/thumb/P/v4/a/b.png/{SCREENSHOT_BOX_PX}x{SCREENSHOT_BOX_PX}bb.jpg",
        ),
        (
            "https://is4-ssl.mzstatic.com/image/thumb/P/v4/x.jpg/576x768bb-60.JPG",
            f"https://is4-ssl.mzstatic.com/image/thumb/P/v4/x.jpg/{SCREENSHOT_BOX_PX}x{SCREENSHOT_BOX_PX}bb.jpg",
        ),
        (
            "https://play-lh.googleusercontent.com/abc_DEF-123",
            f"https://play-lh.googleusercontent.com/abc_DEF-123=w{SCREENSHOT_BOX_PX}-h{SCREENSHOT_BOX_PX}",
        ),
        (
            "https://play-lh.googleusercontent.com/abc=w526-h296-rw",
            f"https://play-lh.googleusercontent.com/abc=w{SCREENSHOT_BOX_PX}-h{SCREENSHOT_BOX_PX}",
        ),
        ("https://is1-ssl.mzstatic.com/image/thumb/odd/shape", "https://is1-ssl.mzstatic.com/image/thumb/odd/shape"),
        ("https://example.com/392x696bb.png", "https://example.com/392x696bb.png"),
        ("http://is1-ssl.mzstatic.com/a/392x696bb.png", "http://is1-ssl.mzstatic.com/a/392x696bb.png"),
    ],
)
def test_screenshot_url_upgrade(url: str, expected: str) -> None:
    assert upgrade_screenshot_url(url) == expected
