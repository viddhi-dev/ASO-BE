"""Gemini provider (app/ai/gemini.py) against a mocked generateContent endpoint, and the shared AI service guards."""

import json
from typing import Any

import httpx
import pytest

from app.ai import gemini
from app.ai.base import AIError, AIQuotaError, AIRequest, ImagePart
from app.ai.fake import FakeProvider
from app.ai.gemini import GeminiProvider, parse_answer
from app.ai.service import AIService
from tests.fakes import FakeKeyValueRedis

REQUEST = AIRequest(system="Be brief.", prompt="Hello", schema={"type": "OBJECT"}, tags={"task": "rewrite"})
MODEL = "gemini-test"


def _answer(obj: dict[str, Any]) -> dict[str, Any]:
    return {"candidates": [{"content": {"parts": [{"text": json.dumps(obj)}]}, "finishReason": "STOP"}]}


def _provider(handler: Any) -> GeminiProvider:
    client = httpx.AsyncClient(base_url="https://gemini.test", transport=httpx.MockTransport(handler))
    return GeminiProvider(client, api_key="test-key", model=MODEL)


@pytest.fixture(autouse=True)
def _no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gemini, "RETRY_DELAY_SECONDS", 0)


async def test_sends_key_in_header_and_returns_the_json_answer() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_answer({"text": "Habit tracker for busy people"}))

    image = ImagePart(data=b"\x89PNG", mime_type="image/png")
    answer = await _provider(handler).generate_json(
        AIRequest(system="S", prompt="P", schema={"type": "OBJECT"}, image=image)
    )

    assert answer == {"text": "Habit tracker for busy people"}
    request = seen[0]
    assert request.url.path == f"/v1beta/models/{MODEL}:generateContent"
    assert request.headers["x-goog-api-key"] == "test-key"
    assert "key=" not in str(request.url)  # never in the URL (logs, proxies)
    body = json.loads(request.content)
    assert body["systemInstruction"]["parts"][0]["text"] == "S"
    assert body["contents"][0]["parts"][1]["inline_data"] == {"mime_type": "image/png", "data": "iVBORw=="}
    assert body["generationConfig"]["responseMimeType"] == "application/json"


async def test_retries_once_on_a_busy_provider() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503) if calls == 1 else httpx.Response(200, json=_answer({"text": "ok"}))

    assert await _provider(handler).generate_json(REQUEST) == {"text": "ok"}
    assert calls == 2


@pytest.mark.parametrize("status", [400, 403, 503])
async def test_errors_become_ai_errors(status: int) -> None:
    with pytest.raises(AIError):
        await _provider(lambda _: httpx.Response(status, json={"error": {"message": "nope"}})).generate_json(REQUEST)


async def test_network_failure_twice_is_an_ai_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("slow", request=request)

    with pytest.raises(AIError, match="not reachable"):
        await _provider(handler).generate_json(REQUEST)


@pytest.mark.parametrize(
    "payload",
    [
        {"promptFeedback": {"blockReason": "SAFETY"}},
        {"candidates": []},
        {"candidates": [{"finishReason": "MAX_TOKENS"}]},
        {"candidates": [{"content": {"parts": [{"text": "not json"}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "[1, 2]"}]}}]},
        [],
    ],
)
def test_unusable_answers_raise(payload: Any) -> None:
    with pytest.raises(AIError):
        parse_answer(payload)


def test_text_split_over_parts_is_joined() -> None:
    payload = {"candidates": [{"content": {"parts": [{"text": '{"text": '}, {"text": '"joined"}'}]}}]}
    assert parse_answer(payload) == {"text": "joined"}


# --- AIService: cache and daily budget -----------------------------------------------------------------------


async def test_identical_requests_are_answered_from_the_cache() -> None:
    provider = FakeProvider()
    service = AIService(provider, FakeKeyValueRedis(), max_calls_per_day=10)  # type: ignore[arg-type]
    request = AIRequest(
        system="S", prompt="P", schema={}, tags={"task": "rewrite", "main": "a", "text": "", "limit": "30"}
    )

    first = await service.generate_json(request)
    second = await service.generate_json(request)

    assert first == second
    assert len(provider.calls) == 1


async def test_the_daily_budget_stops_real_calls() -> None:
    redis = FakeKeyValueRedis()
    service = AIService(FakeProvider(), redis, max_calls_per_day=2)  # type: ignore[arg-type]

    def request(n: int) -> AIRequest:
        return AIRequest(
            system="S", prompt=f"P{n}", schema={}, tags={"task": "rewrite", "main": "a", "text": "", "limit": "30"}
        )

    await service.generate_json(request(1))
    await service.generate_json(request(2))
    with pytest.raises(AIQuotaError):
        await service.generate_json(request(3))
    assert set(redis.ttls.values()) == {2 * 24 * 3600}


async def test_redis_down_skips_cache_and_budget() -> None:
    service = AIService(FakeProvider(), FakeKeyValueRedis(down=True), max_calls_per_day=1)  # type: ignore[arg-type]
    request = AIRequest(system="S", prompt="P", schema={}, tags={"task": "image_text"})
    assert await service.generate_json(request) == await service.generate_json(request)


async def test_disabled_service_raises() -> None:
    service = AIService(None, FakeKeyValueRedis(), max_calls_per_day=1)  # type: ignore[arg-type]
    assert not service.enabled
    with pytest.raises(AIError):
        await service.generate_json(REQUEST)
