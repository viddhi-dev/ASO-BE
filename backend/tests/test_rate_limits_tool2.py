"""Tool 2's named rate limits: each one counts on its own key and window, reads its limit from settings, and
fails open. The Phase 1 limit (tests/test_rate_limit.py) keeps its behaviour."""

from collections.abc import Callable
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.rate_limit import (
    HOUR_SECONDS,
    MINUTE_SECONDS,
    FixedWindowRateLimiter,
    get_rate_limiter,
    retry_message,
)
from tests.fakes import FAKE_NOW, FakeRedis
from tests.images import image_bytes

LIMITS = {
    "rate_limit_apps_search_per_min": 30,
    "rate_limit_apps_resolve_per_min": 30,
    "rate_limit_uploads_per_hour": 60,
    "rate_limit_ocr_jobs_per_hour": 10,
    "rate_limit_job_status_per_min": 600,
}

type Call = Callable[[TestClient], Any]

# (settings field, Redis scope, window, request)
NAMED_LIMITS: list[tuple[str, str, int, Call]] = [
    (
        "rate_limit_apps_search_per_min",
        "apps-search",
        MINUTE_SECONDS,
        lambda client: client.get("/api/v1/apps/search", params={"q": "calm", "store": "play"}),
    ),
    (
        "rate_limit_apps_resolve_per_min",
        "apps-resolve",
        MINUTE_SECONDS,
        lambda client: client.post("/api/v1/apps/resolve", json={"input": "com.calm.android", "store": "play"}),
    ),
    (
        "rate_limit_uploads_per_hour",
        "screenshot-uploads",
        HOUR_SECONDS,
        lambda client: client.post(
            "/api/v1/screenshots/uploads", files={"file": ("a.png", image_bytes(), "image/png")}
        ),
    ),
    (
        "rate_limit_ocr_jobs_per_hour",
        "screenshot-jobs",
        HOUR_SECONDS,
        lambda client: client.post("/api/v1/screenshots/jobs", json={"source": "upload", "uploadIds": []}),
    ),
    (
        "rate_limit_job_status_per_min",
        "screenshot-job-status",
        MINUTE_SECONDS,
        lambda client: client.get("/api/v1/screenshots/jobs/00000000-0000-0000-0000-000000000000"),
    ),
]


def test_defaults_are_the_production_values(monkeypatch: pytest.MonkeyPatch) -> None:
    # docker-compose.yml raises some limits for local testing; the code defaults must stay the production values.
    for name in LIMITS:
        monkeypatch.delenv(name.upper(), raising=False)

    settings = Settings()  # type: ignore[call-arg]  # required fields come from the env

    assert {name: getattr(settings, name) for name in LIMITS} == LIMITS


def test_limits_come_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in LIMITS:
        monkeypatch.setenv(name.upper(), "7")

    settings = Settings()  # type: ignore[call-arg]  # required fields come from the env

    assert {getattr(settings, name) for name in LIMITS} == {7}


@pytest.mark.parametrize(("setting", "scope", "window", "call"), NAMED_LIMITS, ids=[item[1] for item in NAMED_LIMITS])
def test_each_named_limit(
    tool_client: TestClient,
    fake_redis: FakeRedis,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    scope: str,
    window: int,
    call: Call,
) -> None:
    monkeypatch.setattr(get_settings(), setting, 1)

    first = call(tool_client)
    second = call(tool_client)

    assert first.status_code != 429
    assert second.status_code == 429
    assert second.json()["error"]["code"] == "RATE_LIMITED"
    expected_retry = (int(FAKE_NOW // window) + 1) * window - int(FAKE_NOW)
    assert second.headers["Retry-After"] == str(expected_retry)
    [key] = fake_redis.counts
    assert key == f"rate-limit:{scope}:{int(FAKE_NOW // window)}:testclient"
    assert fake_redis.ttls[key] == window


def test_config_is_not_rate_limited(tool_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in LIMITS:
        monkeypatch.setattr(get_settings(), name, 1)

    assert {tool_client.get("/api/v1/screenshots/config").status_code for _ in range(3)} == {200}


@pytest.mark.parametrize("call", [item[3] for item in NAMED_LIMITS], ids=[item[1] for item in NAMED_LIMITS])
def test_named_limits_fail_open(tool_app: FastAPI, tool_client: TestClient, call: Call) -> None:
    tool_app.dependency_overrides[get_rate_limiter] = lambda: FixedWindowRateLimiter(
        FakeRedis(down=True),  # type: ignore[arg-type]  # duck-typed fake Redis
        clock=lambda: FAKE_NOW,
    )

    assert call(tool_client).status_code != 429


@pytest.mark.parametrize(
    ("seconds", "message"),
    [
        (20, "Too many requests. Try again in 20 seconds."),
        (120, "Too many requests. Try again in 120 seconds."),
        (121, "Too many requests. Try again in 3 minutes."),
        (3600, "Too many requests. Try again in 60 minutes."),
    ],
)
def test_retry_message(seconds: int, message: str) -> None:
    assert retry_message(seconds) == message
