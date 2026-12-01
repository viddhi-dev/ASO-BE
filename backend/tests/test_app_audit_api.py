"""POST /api/v1/keyword-density/app and /compare on fake fetchers (no network)."""

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.deps import get_app_service
from app.core.config import get_settings
from app.fetchers.base import AppNotFoundError, StoreApp, StoreAppDetails, StoreUnavailableError
from app.fetchers.cache import JsonCache
from app.fetchers.service import AppService
from tests.fakes import FakeKeyValueRedis
from tests.store_fixtures import CALM_ID, CALM_PACKAGE, CALM_SUBTITLE, FakeAppStore, FakePlay, FakeSubtitles

AUDIT = "/api/v1/keyword-density/app"
COMPARE = "/api/v1/keyword-density/compare"


def _types(response_json: dict[str, Any]) -> list[str]:
    return [detail["type"] for detail in response_json["error"]["details"]]


# --- app audit ---------------------------------------------------------------------------------------------


def test_audit_app_store_app_by_id(tool_client: TestClient, fake_subtitles: FakeSubtitles) -> None:
    response = tool_client.post(
        AUDIT,
        json={
            "input": CALM_ID,
            "store": "appStore",
            "country": "GB",
            "targetKeywords": ["sleep", "meditation"],
            "keywordField": "anxiety,stress,sleep",
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["app"]["appId"] == CALM_ID
    assert body["app"]["country"] == "gb"
    assert body["subtitleFound"] is True
    assert body["fields"]["subtitle"] == CALM_SUBTITLE
    assert body["fields"]["keywordField"] == "anxiety,stress,sleep"
    assert set(body["fields"]) == {"title", "subtitle", "fullDescription", "keywordField"}
    analysis = body["analysis"]
    assert analysis["store"] == "appStore"
    assert analysis["mode"] == "fields"
    score = analysis["score"]
    assert 0 <= score["total"] <= 100
    assert score["primaryKeyword"] == "sleep"
    assert {item["id"] for item in score["items"]} >= {"nameKeyword", "keywordFieldUse", "noDuplicates"}
    assert set(score["fixes"][0]) == {"item", "priority", "pointsLost", "message"} if score["fixes"] else True
    waste = analysis["wasteCheck"]
    assert any(issue["code"] == "KEYWORD_IN_NAME" and issue["word"] == "sleep" for issue in waste["issues"])
    assert fake_subtitles.calls == [(CALM_ID, "gb")]


def test_audit_subtitle_not_found(tool_client: TestClient, fake_subtitles: FakeSubtitles) -> None:
    fake_subtitles.unavailable = True
    response = tool_client.post(AUDIT, json={"input": f"https://apps.apple.com/us/app/calm/id{CALM_ID}"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["subtitleFound"] is False
    assert "subtitle" not in body["fields"]
    keyword_item = next(item for item in body["analysis"]["score"]["items"] if item["id"] == "keywordFieldUse")
    assert keyword_item["status"] == "notChecked"


def test_audit_subtitle_is_cached(tool_client: TestClient, fake_subtitles: FakeSubtitles) -> None:
    for _ in range(2):
        assert tool_client.post(AUDIT, json={"input": CALM_ID, "store": "appStore"}).status_code == 200
    assert len(fake_subtitles.calls) == 1


def test_audit_play_app(tool_client: TestClient, fake_subtitles: FakeSubtitles) -> None:
    response = tool_client.post(
        AUDIT,
        json={"input": f"https://play.google.com/store/apps/details?id={CALM_PACKAGE}", "targetKeywords": ["sleep"]},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["subtitleFound"] is None
    assert set(body["fields"]) <= {"title", "shortDescription", "fullDescription"}
    assert body["fields"]["title"]
    assert body["analysis"]["wasteCheck"] is None
    assert body["analysis"]["score"]["primaryKeyword"] == "sleep"
    assert fake_subtitles.calls == []


@pytest.mark.parametrize(
    ("payload", "expected_type"),
    [
        ({"input": "calm"}, "store_required"),
        ({"input": CALM_PACKAGE, "store": "play", "keywordField": "a,b"}, "field_not_in_store"),
        ({"input": CALM_ID, "store": "appStore", "language": "ja"}, "lang_unsupported"),
        ({"input": CALM_ID, "store": "appStore", "targetKeywords": ["x"] * 11}, "too_long"),
        ({"input": CALM_ID, "store": "appStore", "extra": 1}, "extra_forbidden"),
        ({"input": "https://example.com/app"}, "unsupported_link"),
    ],
)
def test_audit_validation(tool_client: TestClient, payload: dict[str, Any], expected_type: str) -> None:
    response = tool_client.post(AUDIT, json=payload)

    assert response.status_code == 422, response.text
    assert expected_type in _types(response.json())


def test_audit_not_found_and_store_down(tool_client: TestClient, fake_play: FakePlay) -> None:
    missing = tool_client.post(AUDIT, json={"input": "com.example.none", "store": "play"})
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "APP_NOT_FOUND"

    fake_play.unavailable = True
    down = tool_client.post(AUDIT, json={"input": CALM_PACKAGE, "store": "play"})
    assert down.status_code == 502
    assert down.json()["error"]["code"] == "STORE_UNAVAILABLE"


def test_audit_rate_limit(tool_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RATE_LIMIT_APP_AUDIT_PER_HOUR", "1")
    get_settings.cache_clear()
    try:
        assert tool_client.post(AUDIT, json={"input": CALM_PACKAGE, "store": "play"}).status_code == 200
        limited = tool_client.post(AUDIT, json={"input": CALM_PACKAGE, "store": "play"})
    finally:
        get_settings.cache_clear()
    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "RATE_LIMITED"
    assert int(limited.headers["Retry-After"]) > 60  # an hourly window


def test_analyze_fields_mode_returns_score(tool_client: TestClient) -> None:
    response = tool_client.post(
        "/api/v1/keyword-density/analyze",
        json={"mode": "fields", "store": "appStore", "fields": {"title": "Calm Sleep", "keywordField": "sleep"}},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["score"]["version"] == "2"
    assert body["wasteCheck"]["issues"][0]["code"] == "KEYWORD_IN_NAME"


# --- compare -------------------------------------------------------------------------------------------------


def _app(package: str, title: str) -> StoreApp:
    return StoreApp("play", package, title, "Dev", "https://play-lh.googleusercontent.com/i", 4.5, None, f"u/{package}")


LISTINGS = {
    "p.one": ("White Noise: Sleep Sounds", "Rain sounds and white noise for deep sleep", "Sleep sounds. " * 30),
    "p.two": ("Sleep Sounds Pro", "White noise, fan and rain", "Relax with sleep sounds."),
    "p.mine": ("My Sleep App", "Sleep well", "Sleep."),
    "p.three": ("Baby Sleep: White Noise", "Calm rain for babies", "White noise for sleep."),
    "p.four": ("Relax Melodies", "Sleep sounds and meditation", ""),
    "p.broken": ("Broken", "", ""),
    "p.six": ("Rain Sounds", "Rain and thunder", "Rain."),
}


class CompetitorPlay:
    """PlayStoreFetcher with a fixed search result and listings; "p.broken" fails like a store error."""

    def __init__(self, *, search_down: bool = False) -> None:
        self.search_down = search_down
        self.searches: list[str] = []

    async def search(self, term: str, *, country: str, lang: str, limit: int) -> list[StoreApp]:
        self.searches.append(term)
        if self.search_down:
            raise StoreUnavailableError("down")
        return [_app(package, values[0]) for package, values in LISTINGS.items()][:limit]

    async def app(self, package: str, *, country: str, lang: str) -> StoreAppDetails:
        if package == "p.broken":
            raise StoreUnavailableError("broken")
        if package not in LISTINGS:
            raise AppNotFoundError
        title, short, full = LISTINGS[package]
        return StoreAppDetails(
            "play",
            package,
            title,
            "Dev",
            "https://play-lh.googleusercontent.com/i",
            4.5,
            None,
            f"u/{package}",
            country=country,
            short_description=short or None,
            description=full or None,
        )


@pytest.fixture
def competitor_play() -> CompetitorPlay:
    return CompetitorPlay()


@pytest.fixture
def compare_client(tool_app: FastAPI, competitor_play: CompetitorPlay, cache_redis: FakeKeyValueRedis) -> TestClient:
    service = AppService(FakeAppStore(), competitor_play, JsonCache(cache_redis))  # type: ignore[arg-type]
    tool_app.dependency_overrides[get_app_service] = lambda: service
    return TestClient(tool_app, raise_server_exceptions=False)


def test_compare_top_five(compare_client: TestClient, competitor_play: CompetitorPlay) -> None:
    response = compare_client.post(
        COMPARE,
        json={
            "store": "play",
            "keyword": "sleep sounds",
            "excludeAppId": "p.mine",
            "fields": {"title": "My Sleep App", "shortDescription": "Sleep well", "fullDescription": "Sleep."},
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    ranks = [competitor["rank"] for competitor in body["competitors"]]
    assert ranks == [1, 2, 4, 5]  # p.mine (3) left out, p.broken (6) skipped, top 5 stops there
    assert body["skipped"] == 1
    first = body["competitors"][0]
    assert first["app"]["appId"] == "p.one"
    assert set(first["fields"]) == {"title", "shortDescription"}
    assert [(item["field"], item["found"]) for item in first["placement"]] == [
        ("title", True),
        ("shortDescription", False),
    ]
    assert first["descriptionCount"] == 30
    assert 0 <= first["score"] <= 100
    assert first["subtitleFound"] is None
    gaps = {gap["phrase"]: gap for gap in body["gaps"]}
    assert "white noise" in gaps
    assert gaps["white noise"]["usedBy"] >= 2
    assert "sleep" not in gaps  # in your listing
    assert competitor_play.searches == ["sleep sounds"]


def test_compare_store_down(compare_client: TestClient, competitor_play: CompetitorPlay) -> None:
    competitor_play.search_down = True
    response = compare_client.post(COMPARE, json={"store": "play", "keyword": "sleep"})

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "STORE_UNAVAILABLE"


@pytest.mark.parametrize(
    ("payload", "expected_type"),
    [
        ({"store": "play"}, "missing"),
        ({"store": "play", "keyword": "  "}, "target_keyword_length"),
        ({"store": "play", "keyword": "sleep", "fields": {"subtitle": "x"}}, "field_not_in_store"),
        ({"store": "appStore", "keyword": "sleep", "language": "xx"}, "lang_unsupported"),
    ],
)
def test_compare_validation(compare_client: TestClient, payload: dict[str, Any], expected_type: str) -> None:
    response = compare_client.post(COMPARE, json=payload)

    assert response.status_code == 422, response.text
    assert expected_type in _types(response.json())
