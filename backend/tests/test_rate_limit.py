"""Per-IP fixed-window rate limiting (fake Redis only), its use on the analyze endpoint, and the client IP."""

import asyncio
import logging
from ipaddress import ip_network

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.core import rate_limit
from app.core.config import Settings, get_settings
from app.core.rate_limit import FixedWindowRateLimiter, RateLimitResult, client_ip, get_rate_limiter
from tests.fakes import FAKE_NOW, FakeRedis

ANALYZE = "/api/v1/keyword-density/analyze"
BODY = {"mode": "paste", "text": "sleep tracker"}


def _limiter(redis: FakeRedis, now: float = FAKE_NOW) -> FixedWindowRateLimiter:
    return FixedWindowRateLimiter(redis, clock=lambda: now)  # type: ignore[arg-type]  # duck-typed fake Redis


# --- limiter ---------------------------------------------------------------------------------------------


async def test_allows_up_to_the_limit_then_blocks(fake_redis: FakeRedis) -> None:
    limiter = _limiter(fake_redis)

    results = [await limiter.hit("test", "1.2.3.4", limit=3, window_seconds=60) for _ in range(4)]

    assert [result.allowed for result in results] == [True, True, True, False]
    assert results[-1] == RateLimitResult(allowed=False, count=4, retry_after_seconds=20)  # window ends at 1,020 s
    assert fake_redis.ttls == {"rate-limit:test:16:1.2.3.4": 60}


async def test_retry_after_rounds_up_and_is_at_least_one_second(fake_redis: FakeRedis) -> None:
    result = await _limiter(fake_redis, now=1_019.5).hit("test", "ip", limit=0, window_seconds=60)

    assert result.retry_after_seconds == 1


async def test_new_window_starts_a_new_count(fake_redis: FakeRedis) -> None:
    await _limiter(fake_redis, now=1_019.0).hit("test", "ip", limit=1, window_seconds=60)

    result = await _limiter(fake_redis, now=1_020.0).hit("test", "ip", limit=1, window_seconds=60)

    assert result.allowed
    assert result.count == 1


async def test_buckets_are_per_client_and_per_scope(fake_redis: FakeRedis) -> None:
    limiter = _limiter(fake_redis)
    await limiter.hit("analyze", "1.1.1.1", limit=1, window_seconds=60)

    assert (await limiter.hit("analyze", "2.2.2.2", limit=1, window_seconds=60)).allowed
    assert (await limiter.hit("other", "1.1.1.1", limit=1, window_seconds=60)).allowed
    assert not (await limiter.hit("analyze", "1.1.1.1", limit=1, window_seconds=60)).allowed


def test_limit_comes_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_settings().rate_limit_analyze_per_min == 60

    monkeypatch.setenv("RATE_LIMIT_ANALYZE_PER_MIN", "5")

    assert Settings().rate_limit_analyze_per_min == 5  # type: ignore[call-arg]  # required fields come from the env


# --- endpoint --------------------------------------------------------------------------------------------


@pytest.fixture
def low_limit(monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(get_settings(), "rate_limit_analyze_per_min", 2)
    return 2


@pytest.mark.usefixtures("low_limit")
def test_analyze_returns_429_with_retry_after(client: TestClient) -> None:
    assert [client.post(ANALYZE, json=BODY).status_code for _ in range(2)] == [200, 200]

    response = client.post(ANALYZE, json=BODY)

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "20"
    assert response.json() == {
        "error": {"code": "RATE_LIMITED", "message": "Too many requests. Try again in 20 seconds."}
    }


@pytest.mark.usefixtures("low_limit")
def test_forwarded_for_header_does_not_pick_a_new_bucket(client: TestClient) -> None:
    # TestClient is not a trusted proxy, so uvicorn-style proxy headers are ignored and the peer address is used.
    statuses = [
        client.post(ANALYZE, json=BODY, headers={"X-Forwarded-For": f"10.0.0.{i}"}).status_code for i in range(3)
    ]

    assert statuses == [200, 200, 429]


@pytest.mark.usefixtures("low_limit")
def test_invalid_requests_count_too(client: TestClient) -> None:
    assert [client.post(ANALYZE, json={"mode": "paste"}).status_code for _ in range(3)] == [422, 422, 429]


@pytest.mark.usefixtures("low_limit")
def test_config_is_not_rate_limited(client: TestClient) -> None:
    assert {client.get("/api/v1/keyword-density/config").status_code for _ in range(5)} == {200}


def test_redis_down_fails_open(app: FastAPI, client: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    app.dependency_overrides[get_rate_limiter] = lambda: _limiter(FakeRedis(down=True))

    with caplog.at_level(logging.WARNING, logger="app.core.rate_limit"):
        response = client.post(ANALYZE, json=BODY)

    assert response.status_code == 200
    assert "Redis unavailable: ConnectionError" in caplog.text


def test_slow_redis_fails_open(app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    class _SlowLimiter(FixedWindowRateLimiter):
        async def hit(self, scope: str, client_id: str, *, limit: int, window_seconds: int) -> RateLimitResult:
            await asyncio.sleep(5)
            raise AssertionError("timed out before this point")

    monkeypatch.setattr(rate_limit, "REDIS_TIMEOUT_SECONDS", 0.05)
    app.dependency_overrides[get_rate_limiter] = lambda: _SlowLimiter(FakeRedis())  # type: ignore[arg-type]  # fake

    assert client.post(ANALYZE, json=BODY).status_code == 200


# --- client IP -------------------------------------------------------------------------------------------


def _request(peer: str, headers: dict[str, str] | None = None) -> Request:
    raw = [(name.lower().encode(), value.encode()) for name, value in (headers or {}).items()]
    return Request({"type": "http", "client": (peer, 50_000), "headers": raw})


def _behind_cloudflare() -> Settings:
    return get_settings().model_copy(
        update={"trusted_proxy_ips": [ip_network("172.16.0.0/12")], "trusted_client_ip_header": "cf-connecting-ip"}
    )


def test_peer_address_is_the_client_by_default() -> None:
    spoofed = {"X-Forwarded-For": "9.9.9.9", "CF-Connecting-IP": "8.8.8.8"}

    assert client_ip(_request("203.0.113.7", spoofed)) == "203.0.113.7"


def test_edge_header_is_read_only_from_a_trusted_proxy() -> None:
    settings = _behind_cloudflare()
    headers = {"CF-Connecting-IP": "198.51.100.23", "X-Forwarded-For": "9.9.9.9"}

    assert client_ip(_request("172.18.0.5", headers), settings) == "198.51.100.23"
    # A client that reaches the api directly cannot pick its own bucket with a forged header.
    assert client_ip(_request("203.0.113.7", headers), settings) == "203.0.113.7"


def test_trusted_proxy_without_a_valid_header_counts_as_itself() -> None:
    settings = _behind_cloudflare()

    assert client_ip(_request("172.18.0.5"), settings) == "172.18.0.5"
    assert client_ip(_request("172.18.0.5", {"CF-Connecting-IP": "not-an-ip"}), settings) == "172.18.0.5"
    assert client_ip(_request("172.18.0.5", {"CF-Connecting-IP": "1.1.1.1, 198.51.100.23"}), settings) == (
        "198.51.100.23"
    )


def test_ipv6_clients_share_a_bucket_per_64() -> None:
    first = client_ip(_request("2001:db8:1234:5678::1"))
    second = client_ip(_request("2001:db8:1234:5678:ffff:ffff:ffff:ffff"))

    assert first == second == "2001:db8:1234:5678::/64"
    assert client_ip(_request("2001:db8:1234:5679::1")) != first
    assert client_ip(_request("::ffff:203.0.113.7")) == "203.0.113.7"  # IPv4-mapped is the IPv4 client


def test_trusted_proxy_setting_parses_a_comma_separated_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRUSTED_PROXY_IPS", "10.0.0.1, 172.16.0.0/12")
    monkeypatch.setenv("TRUSTED_CLIENT_IP_HEADER", " CF-Connecting-IP ")

    settings = Settings()  # type: ignore[call-arg]  # required fields come from the env

    assert settings.trusted_proxy_ips == [ip_network("10.0.0.1/32"), ip_network("172.16.0.0/12")]
    assert settings.trusted_client_ip_header == "cf-connecting-ip"
