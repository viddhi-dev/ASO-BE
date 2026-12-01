"""GET /api/v1/apps/search and POST /api/v1/apps/resolve on the recorded store fixtures (no network)."""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.store_fixtures import CALM_ID, CALM_PACKAGE, FakeAppStore, FakePlay

SEARCH = "/api/v1/apps/search"
RESOLVE = "/api/v1/apps/resolve"
SUMMARY_KEYS = {"store", "appId", "title", "developer", "iconUrl", "rating", "ratingCount", "url"}
DETAILS_KEYS = SUMMARY_KEYS | {"country", "screenshots", "shortDescription", "description", "genre"}


def _types(response_json: dict[str, Any]) -> list[str]:
    return [detail["type"] for detail in response_json["error"]["details"]]


# --- search ----------------------------------------------------------------------------------------------


def test_search_app_store(tool_client: TestClient, fake_app_store: FakeAppStore) -> None:
    response = tool_client.get(SEARCH, params={"q": " calm ", "store": "appStore", "country": "US", "limit": 2})

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 2
    assert set(results[0]) == SUMMARY_KEYS
    assert results[0]["appId"] == CALM_ID
    assert fake_app_store.calls == [("search", "calm", "us")]  # trimmed query, lower-case country


def test_search_play_with_defaults(tool_client: TestClient, fake_play: FakePlay) -> None:
    response = tool_client.get(SEARCH, params={"q": "calm", "store": "play"})

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 8  # default limit
    assert results[0]["appId"] == CALM_PACKAGE
    assert results[0]["ratingCount"] is None
    assert fake_play.calls == [("search", "calm", "us")]


@pytest.mark.parametrize(
    ("params", "expected_type"),
    [
        ({"q": " c ", "store": "play"}, "string_too_short"),
        ({"q": "x" * 101, "store": "play"}, "string_too_long"),
        ({"store": "play"}, "missing"),
        ({"q": "calm"}, "missing"),
        ({"q": "calm", "store": "ios"}, "literal_error"),
        ({"q": "calm", "store": "play", "country": "zz"}, "country_unsupported"),
        ({"q": "calm", "store": "play", "country": "usa"}, "country_unsupported"),
        ({"q": "calm", "store": "play", "lang": "english"}, "lang_unsupported"),
        # A fixed list, not any 2-3 letters: lang is part of the store cache key (no cache bypass by lang).
        ({"q": "calm", "store": "play", "lang": "ab"}, "lang_unsupported"),
        ({"q": "calm", "store": "play", "lang": "ja"}, "lang_unsupported"),
        ({"q": "calm", "store": "play", "limit": 0}, "greater_than_equal"),
        ({"q": "calm", "store": "play", "limit": 11}, "less_than_equal"),
    ],
)
def test_search_validation(tool_client: TestClient, params: dict[str, Any], expected_type: str) -> None:
    response = tool_client.get(SEARCH, params=params)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert expected_type in _types(response.json())


def test_search_store_down_is_502(tool_client: TestClient, fake_play: FakePlay) -> None:
    fake_play.unavailable = True

    response = tool_client.get(SEARCH, params={"q": "calm", "store": "play"})

    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "STORE_UNAVAILABLE"
    assert "upload the screenshots instead" in error["message"]


# --- resolve ---------------------------------------------------------------------------------------------


def test_resolve_app_store_link_uses_the_link_country(tool_client: TestClient, fake_app_store: FakeAppStore) -> None:
    response = tool_client.post(
        RESOLVE, json={"input": "https://apps.apple.com/gb/app/calm/id571800810", "country": "us"}
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body) == DETAILS_KEYS
    assert body["country"] == "gb"
    assert body["appId"] == CALM_ID
    assert set(body["screenshots"]) == {"iphone", "ipad", "android"}
    assert len(body["screenshots"]["iphone"]) == 6
    assert body["screenshots"]["iphone"][0].endswith("/4000x4000bb.jpg")
    assert body["shortDescription"] is None
    assert fake_app_store.calls == [("id", CALM_ID, "gb")]


def test_resolve_play_link(tool_client: TestClient) -> None:
    response = tool_client.post(
        RESOLVE, json={"input": "https://play.google.com/store/apps/details?id=com.calm.android&gl=de"}
    )

    assert response.status_code == 200
    body = response.json()
    assert (body["store"], body["appId"], body["country"]) == ("play", CALM_PACKAGE, "de")
    assert body["screenshots"]["android"]
    assert body["screenshots"]["iphone"] == []


@pytest.mark.parametrize(
    ("payload", "kind"),
    [
        ({"input": "571800810", "store": "appStore"}, "id"),
        ({"input": "com.calm.calmapp", "store": "appStore", "country": "US"}, "bundleId"),
    ],
)
def test_resolve_app_store_ids(
    tool_client: TestClient, fake_app_store: FakeAppStore, payload: dict[str, str], kind: str
) -> None:
    response = tool_client.post(RESOLVE, json=payload)

    assert response.status_code == 200
    assert response.json()["country"] == "us"
    assert fake_app_store.calls[0][0] == kind


def test_resolve_package_name(tool_client: TestClient) -> None:
    response = tool_client.post(RESOLVE, json={"input": CALM_PACKAGE, "store": "play", "country": "gb"})

    assert response.status_code == 200
    assert response.json()["country"] == "gb"


@pytest.mark.parametrize(
    ("payload", "expected_type"),
    [
        ({"input": "https://example.com/app/id1"}, "unsupported_link"),
        ({"input": "https://apps.apple.com/us/developer/x/id1"}, "unsupported_link"),
        ({"input": "571800810"}, "store_required"),
        ({"input": "calm", "store": "appStore"}, "invalid_app_id"),
        ({"input": ""}, "string_too_short"),
        ({"input": "x" * 501, "store": "play"}, "string_too_long"),
        ({"input": "571800810", "store": "appStore", "country": "xx"}, "country_unsupported"),
        ({"input": "571800810", "store": "appStore", "extra": 1}, "extra_forbidden"),
    ],
)
def test_resolve_validation(tool_client: TestClient, payload: dict[str, Any], expected_type: str) -> None:
    response = tool_client.post(RESOLVE, json=payload)

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert expected_type in _types(body)


def test_resolve_unsupported_link_points_at_the_input(tool_client: TestClient) -> None:
    response = tool_client.post(RESOLVE, json={"input": "https://example.com/x"})

    [detail] = response.json()["error"]["details"]
    assert detail["loc"] == ["body", "input"]


def test_resolve_unknown_app_is_404(tool_client: TestClient) -> None:
    response = tool_client.post(RESOLVE, json={"input": "123", "store": "appStore", "country": "fr"})

    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "APP_NOT_FOUND", "message": "No such app in the App Store for country FR."}
    }


def test_resolve_store_down_is_502(tool_client: TestClient, fake_app_store: FakeAppStore) -> None:
    fake_app_store.unavailable = True

    response = tool_client.post(RESOLVE, json={"input": CALM_ID, "store": "appStore"})

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "STORE_UNAVAILABLE"


def test_resolve_is_cached(tool_client: TestClient, fake_play: FakePlay) -> None:
    for _ in range(3):
        assert tool_client.post(RESOLVE, json={"input": CALM_PACKAGE, "store": "play"}).status_code == 200

    assert len(fake_play.calls) == 1
