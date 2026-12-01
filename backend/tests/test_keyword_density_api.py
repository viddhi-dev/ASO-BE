"""POST /api/v1/keyword-density/analyze and GET /api/v1/keyword-density/config."""

from typing import Any

import pytest
from fastapi.testclient import TestClient

ANALYZE = "/api/v1/keyword-density/analyze"
CONFIG = "/api/v1/keyword-density/config"

TOP_LEVEL_KEYS = {
    "language",
    "store",
    "mode",
    "stats",
    "fields",
    "keywords",
    "targets",
    "warnings",
    "score",
    "wasteCheck",
}
STATS_KEYS = {"totalWords", "uniqueWords", "characters", "charactersNoSpaces", "sentences", "stopWordsRemoved"}


def _post(client: TestClient, body: dict[str, Any]) -> Any:
    return client.post(ANALYZE, json=body)


def _validation_error(client: TestClient, body: dict[str, Any]) -> list[dict[str, Any]]:
    response = _post(client, body)
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR"
    assert error["message"] == "Request validation failed"
    return error["details"]


# --- happy paths -----------------------------------------------------------------------------------------


def test_paste_mode(client: TestClient) -> None:
    body = {"mode": "paste", "text": "Sleep tracker app. Best sleep tracker!", "targetKeywords": ["sleep tracker"]}

    response = _post(client, body)

    assert response.status_code == 200
    data = response.json()
    assert set(data) == TOP_LEVEL_KEYS
    assert data["language"] == "en"
    assert data["store"] is None
    assert data["mode"] == "paste"
    assert data["score"] is None
    assert data["wasteCheck"] is None
    assert data["fields"] == []
    assert data["stats"] == {
        "totalWords": 6,
        "uniqueWords": 4,
        "characters": 38,
        "charactersNoSpaces": 33,
        "sentences": 2,
        "stopWordsRemoved": 0,
    }
    assert set(data["keywords"]) == {"1", "2", "3"}
    assert data["keywords"]["2"][0] == {"phrase": "sleep tracker", "count": 2, "density": 33.33, "fields": {}}
    assert data["targets"] == [{"keyword": "sleep tracker", "count": 2, "density": 33.33, "fields": {}, "status": "ok"}]
    assert data["warnings"] == []


def test_fields_mode_play(client: TestClient) -> None:
    body = {
        "mode": "fields",
        "store": "play",
        "language": "en",
        "fields": {
            "title": "Sleep Tracker: Calm Sounds",
            "shortDescription": "Track your sleep and relax with calm sounds",
            "fullDescription": "",
        },
        "targetKeywords": ["calm sounds", "meditation"],
        "options": {"removeStopWords": True, "minCount": 1},
    }

    response = _post(client, body)

    assert response.status_code == 200
    data = response.json()
    assert data["store"] == "play"
    assert [field["field"] for field in data["fields"]] == ["title", "shortDescription", "fullDescription"]
    assert data["fields"][0] == {
        "field": "title",
        "label": "Title",
        "length": 26,
        "limit": 30,
        "status": "ok",
        "indexed": True,
        "words": 4,
    }
    assert data["targets"][0]["fields"] == {"title": 1, "shortDescription": 1}
    assert {row["phrase"]: row["fields"] for row in data["keywords"]["2"]}["calm sounds"] == {
        "title": 1,
        "shortDescription": 1,
    }
    assert [(w["code"], w.get("field") or w.get("keyword")) for w in data["warnings"]] == [
        ("TARGET_MISSING", "meditation"),
        ("FIELD_EMPTY", "fullDescription"),
    ]


def test_fields_mode_app_store(client: TestClient) -> None:
    body = {
        "mode": "fields",
        "store": "appStore",
        "fields": {
            "title": "Calm",
            "subtitle": "Sleep & Meditation",
            "keywordField": "sleep,relax,white noise",
            "promotionalText": "New sleep stories every week",
            "fullDescription": "Calm helps you sleep.",
        },
    }

    response = _post(client, body)

    assert response.status_code == 200
    data = response.json()
    assert [(f["field"], f["label"], f["limit"], f["indexed"]) for f in data["fields"]] == [
        ("title", "App name", 30, True),
        ("subtitle", "Subtitle", 30, True),
        ("keywordField", "Keyword field", 100, True),
        ("promotionalText", "Promotional text", 170, False),
        ("fullDescription", "Description", 4000, False),
    ]
    not_indexed = [w for w in data["warnings"] if w["code"] == "FIELD_NOT_INDEXED"]
    assert [w["field"] for w in not_indexed] == ["promotionalText", "fullDescription"]
    assert all("keyword" not in w for w in not_indexed)  # optional keys are left out, not null


def test_options_and_language_are_normalized(client: TestClient) -> None:
    body = {"mode": "paste", "text": "the app. the app", "language": " EN ", "options": {"removeStopWords": False}}

    data = _post(client, body).json()

    assert data["language"] == "en"
    assert {row["phrase"] for row in data["keywords"]["1"]} == {"the", "app"}


def test_paste_mode_echoes_optional_store(client: TestClient) -> None:
    assert _post(client, {"mode": "paste", "store": "appStore", "text": "x"}).json()["store"] == "appStore"


@pytest.mark.parametrize("language", ["es", "pt", "fr", "de", "it", "nl", "ru", "tr", "id", "hi", "ar"])
def test_every_supported_language(client: TestClient, language: str) -> None:
    response = _post(client, {"mode": "paste", "language": language, "text": "app app"})

    assert response.status_code == 200
    assert response.json()["language"] == language


def test_targets_are_trimmed_and_deduped_case_insensitively(client: TestClient) -> None:
    body = {
        "mode": "paste",
        "text": "sleep tracker",
        "targetKeywords": ["  Sleep   Tracker ", "sleep tracker", "SLEEP"],
    }

    targets = _post(client, body).json()["targets"]

    assert [target["keyword"] for target in targets] == ["Sleep Tracker", "SLEEP"]


def test_snake_case_keys_never_leave_the_api(client: TestClient) -> None:
    body = {"mode": "fields", "store": "play", "fields": {"title": "Sleep"}, "targetKeywords": ["sleep"]}
    raw = _post(client, body).text

    for snake in ("total_words", "short_description", "stop_words_removed", "characters_no_spaces"):
        assert snake not in raw


# --- validation errors -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "loc", "error_type"),
    [
        ({"text": "x"}, ["body", "mode"], "missing"),
        ({"mode": "other", "text": "x"}, ["body", "mode"], "literal_error"),
        ({"mode": "fields", "fields": {"title": "x"}}, ["body", "store"], "store_required"),
        ({"mode": "fields", "store": "ios", "fields": {"title": "x"}}, ["body", "store"], "literal_error"),
        ({"mode": "fields", "store": "play"}, ["body", "fields"], "fields_required"),
        (
            {"mode": "fields", "store": "play", "fields": {"title": "x"}, "text": "x"},
            ["body", "text"],
            "text_not_allowed",
        ),
        ({"mode": "paste"}, ["body", "text"], "text_required"),
        ({"mode": "paste", "text": "x", "fields": {"title": "x"}}, ["body", "fields"], "fields_not_allowed"),
        ({"mode": "paste", "text": ""}, ["body", "text"], "string_too_short"),
        ({"mode": "paste", "text": " \n\t "}, ["body", "text"], "text_blank"),
        ({"mode": "paste", "text": "a" * 20_001}, ["body", "text"], "string_too_long"),
        (
            {"mode": "fields", "store": "play", "fields": {"fullDescription": "a" * 10_001}},
            ["body", "fields", "fullDescription"],
            "string_too_long",
        ),
        ({"mode": "fields", "store": "play", "fields": {"subtitle": "x"}}, ["body", "fields"], "field_not_in_store"),
        (
            {"mode": "fields", "store": "appStore", "fields": {"shortDescription": "x"}},
            ["body", "fields"],
            "field_not_in_store",
        ),
        ({"mode": "fields", "store": "play", "fields": {"foo": "x"}}, ["body", "fields", "foo"], "extra_forbidden"),
        (
            {"mode": "fields", "store": "play", "fields": {"title": " ", "fullDescription": ""}},
            ["body", "fields"],
            "fields_empty",
        ),
        ({"mode": "fields", "store": "play", "fields": {}}, ["body", "fields"], "fields_empty"),
        (
            {"mode": "paste", "text": "x", "targetKeywords": [f"k{i}" for i in range(11)]},
            ["body", "targetKeywords"],
            "too_long",
        ),
        (
            {"mode": "paste", "text": "x", "targetKeywords": ["a" * 51]},
            ["body", "targetKeywords", 0],
            "target_keyword_length",
        ),
        (
            {"mode": "paste", "text": "x", "targetKeywords": ["ok", "   "]},
            ["body", "targetKeywords", 1],
            "target_keyword_length",
        ),
        (
            {"mode": "paste", "text": "x", "targetKeywords": ["!!! 🔥"]},
            ["body", "targetKeywords", 0],
            "target_keyword_no_words",
        ),
        (
            {"mode": "paste", "text": "x", "options": {"minCount": 0}},
            ["body", "options", "minCount"],
            "greater_than_equal",
        ),
        (
            {"mode": "paste", "text": "x", "options": {"minCount": 11}},
            ["body", "options", "minCount"],
            "less_than_equal",
        ),
        ({"mode": "paste", "text": "x", "options": {"stem": True}}, ["body", "options", "stem"], "extra_forbidden"),
        ({"mode": "paste", "text": "x", "country": "us"}, ["body", "country"], "extra_forbidden"),
        ({"mode": "paste", "text": "x", "language": "xx"}, ["body", "language"], "language_unsupported"),
        # NFKC turns U+FDFA into 18 characters: within the raw cap, far over it once normalized.
        ({"mode": "paste", "text": "\ufdfa" * 20_000}, ["body", "text"], "too_long_normalized"),
        (
            {"mode": "fields", "store": "appStore", "fields": {"fullDescription": "\ufdfa" * 10_000}},
            ["body", "fields", "fullDescription"],
            "too_long_normalized",
        ),
    ],
)
def test_validation_errors(client: TestClient, body: dict[str, Any], loc: list[str | int], error_type: str) -> None:
    details = _validation_error(client, body)

    assert {"loc": loc, "type": error_type} in [{"loc": d["loc"], "type": d["type"]} for d in details], details
    assert all(set(detail) == {"loc", "msg", "type"} for detail in details)


@pytest.mark.parametrize("language", ["ja", "ko", "zh"])
def test_cjk_languages_are_not_supported_yet(client: TestClient, language: str) -> None:
    details = _validation_error(client, {"mode": "paste", "text": "x", "language": language})

    assert details == [
        {
            "loc": ["body", "language"],
            "msg": f"Language '{language}' is not supported yet",
            "type": "language_not_supported_yet",
        }
    ]


def test_long_language_value_is_not_echoed(client: TestClient) -> None:
    response = _post(client, {"mode": "paste", "text": "x", "language": "x" * 10_000})

    assert response.status_code == 422
    assert len(response.content) < 500
    assert response.json()["error"]["details"] == [
        {"loc": ["body", "language"], "msg": "Unsupported language", "type": "language_unsupported"}
    ]


def test_targets_dedupe_with_the_language_case_rules(client: TestClient) -> None:
    light = "\N{LATIN SMALL LETTER DOTLESS I}ş\N{LATIN SMALL LETTER DOTLESS I}k"  # Turkish "light"
    body = {"mode": "paste", "language": "tr", "text": light, "targetKeywords": ["IŞIK", light]}

    assert [target["keyword"] for target in _post(client, body).json()["targets"]] == ["IŞIK"]


def test_invalid_field_message_names_the_field(client: TestClient) -> None:
    details = _validation_error(client, {"mode": "fields", "store": "play", "fields": {"subtitle": "x", "title": "y"}})

    assert details[0]["msg"] == "Not a field in Google Play: subtitle"


def test_invalid_field_message_uses_the_store_name(client: TestClient) -> None:
    details = _validation_error(
        client, {"mode": "fields", "store": "appStore", "fields": {"shortDescription": "x", "title": "y"}}
    )

    assert details[0]["msg"] == "Not a field in App Store: shortDescription"


# --- config ----------------------------------------------------------------------------------------------


def test_config(client: TestClient) -> None:
    response = client.get(CONFIG)

    assert response.status_code == 200
    assert response.json() == {
        "stores": {
            "play": [
                {"field": "title", "label": "Title", "limit": 30, "indexed": True},
                {"field": "shortDescription", "label": "Short description", "limit": 80, "indexed": True},
                {"field": "fullDescription", "label": "Full description", "limit": 4000, "indexed": True},
            ],
            "appStore": [
                {"field": "title", "label": "App name", "limit": 30, "indexed": True},
                {"field": "subtitle", "label": "Subtitle", "limit": 30, "indexed": True},
                {"field": "keywordField", "label": "Keyword field", "limit": 100, "indexed": True},
                {"field": "promotionalText", "label": "Promotional text", "limit": 170, "indexed": False},
                {"field": "fullDescription", "label": "Description", "limit": 4000, "indexed": False},
            ],
        },
        "languages": [
            {"code": "en", "name": "English"},
            {"code": "es", "name": "Spanish"},
            {"code": "pt", "name": "Portuguese"},
            {"code": "fr", "name": "French"},
            {"code": "de", "name": "German"},
            {"code": "it", "name": "Italian"},
            {"code": "nl", "name": "Dutch"},
            {"code": "ru", "name": "Russian"},
            {"code": "tr", "name": "Turkish"},
            {"code": "id", "name": "Indonesian"},
            {"code": "hi", "name": "Hindi"},
            {"code": "ar", "name": "Arabic"},
        ],
        "limits": {"maxTargets": 10, "maxPasteChars": 20000, "maxFieldChars": 10000, "minWordsForDensityCheck": 50},
    }


def test_screenshot_captions_check_the_app_store_screenshot_item(client: TestClient) -> None:
    body = {
        "mode": "fields",
        "store": "appStore",
        "fields": {"title": "Calm: Sleep & Meditation"},
        "targetKeywords": ["sleep"],
        "screenshotCaptions": ["Better sleep tonight"],
    }
    data = _post(client, body).json()
    item = next(item for item in data["score"]["items"] if item["id"] == "screenshotKeywords")
    assert (item["points"], item["status"]) == (10, "pass")
    assert data["score"]["version"] == "2"


@pytest.mark.parametrize(
    ("change", "error_type"),
    [
        ({"mode": "paste", "text": "Sleep", "store": None, "fields": None}, "captions_not_allowed"),
        ({"screenshotCaptions": ["x"] * 11}, "too_long"),
        ({"screenshotCaptions": ["x" * 501]}, "string_too_long"),
    ],
)
def test_invalid_screenshot_captions(client: TestClient, change: dict[str, object], error_type: str) -> None:
    body = {"mode": "fields", "store": "appStore", "fields": {"title": "Calm"}, "screenshotCaptions": ["Sleep"]}
    body = {key: value for key, value in {**body, **change}.items() if value is not None}
    response = _post(client, body)
    assert response.status_code == 422
    assert error_type in {detail["type"] for detail in response.json()["error"]["details"]}
