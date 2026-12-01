"""Per-client-IP fixed-window rate limits in Redis. Fails open: a Redis outage never blocks the tools."""

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from ipaddress import IPv4Address, IPv6Address, ip_address, ip_network
from typing import Annotated

from fastapi import Depends, Request, status
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.config import Settings, get_settings
from app.core.errors import AppError

logger = logging.getLogger(__name__)

MINUTE_SECONDS = 60
HOUR_SECONDS = 3600
RATE_LIMIT_WINDOW_SECONDS = MINUTE_SECONDS  # default window (Phase 1 limits are per minute)
# IPv6 clients share one bucket per /64, the smallest network a home or cloud host is usually given.
IPV6_BUCKET_PREFIX = 64
# Redis is created without a socket timeout (app/main.py); a slow Redis must not stall every request.
REDIS_TIMEOUT_SECONDS = 0.5
# Up to this wait the 429 message counts seconds; above it, minutes (an hourly window can be 59 minutes away).
MAX_RETRY_SECONDS_SHOWN = 120
_KEY_PREFIX = "rate-limit"

type Clock = Callable[[], float]


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    allowed: bool
    count: int
    retry_after_seconds: int


class FixedWindowRateLimiter:
    """Counts hits per (scope, client, window). The window index is part of the key, so keys expire alone."""

    def __init__(self, redis: Redis, *, clock: Clock = time.time) -> None:
        self._redis = redis
        self._clock = clock

    async def hit(self, scope: str, client_id: str, *, limit: int, window_seconds: int) -> RateLimitResult:
        now = self._clock()
        window = int(now // window_seconds)
        key = f"{_KEY_PREFIX}:{scope}:{window}:{client_id}"
        # MULTI/EXEC: the counter never exists without its expiry, even if this process dies in between.
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, window_seconds)
            count, _ = await pipe.execute()
        retry_after = max(1, math.ceil((window + 1) * window_seconds - now))
        return RateLimitResult(allowed=int(count) <= limit, count=int(count), retry_after_seconds=retry_after)


def _parse_ip(value: str) -> IPv4Address | IPv6Address | None:
    try:
        address = ip_address(value.strip())
    except ValueError:
        return None
    if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped  # "::ffff:1.2.3.4" is the IPv4 client 1.2.3.4
    return address


def _bucket(address: IPv4Address | IPv6Address) -> str:
    """One IPv4 address, or a whole IPv6 /64: one home or cloud host gets 2^64 addresses to rotate through."""
    if isinstance(address, IPv6Address):
        return str(ip_network(f"{address}/{IPV6_BUCKET_PREFIX}", strict=False))
    return str(address)


def client_ip(request: Request, settings: Settings | None = None) -> str:
    """Rate-limit bucket of the client: its IP address (IPv6: its /64 network).

    The TCP peer is the client unless it is a trusted proxy (TRUSTED_PROXY_IPS). Only then is the edge's
    client-IP header (TRUSTED_CLIENT_IP_HEADER, e.g. Cloudflare's CF-Connecting-IP) believed; a client that
    reaches the api directly cannot pick its own bucket with a forged header. X-Forwarded-For is never read:
    the Next.js rewrite passes the client's own value through unchanged (see backend/Dockerfile).
    """
    settings = settings or get_settings()
    peer = request.client.host if request.client else "unknown"
    peer_ip = _parse_ip(peer)
    if peer_ip is None:
        return peer  # not an IP (a unix socket or the test client): one bucket per peer
    header = settings.trusted_client_ip_header
    if header and any(peer_ip in network for network in settings.trusted_proxy_ips):
        # The proxy nearest to us appends last, so the rightmost entry is the one it vouches for.
        forwarded = _parse_ip(request.headers.get(header, "").rsplit(",", 1)[-1])
        if forwarded is not None:
            return _bucket(forwarded)
    return _bucket(peer_ip)


def get_rate_limiter(request: Request) -> FixedWindowRateLimiter:
    """Dependency; tests override it with a limiter on a fake Redis."""
    return FixedWindowRateLimiter(request.app.state.redis)


def retry_message(seconds: int) -> str:
    """429 message: seconds for short waits (the Phase 1 per-minute text), whole minutes for long ones."""
    if seconds <= MAX_RETRY_SECONDS_SHOWN:
        return f"Too many requests. Try again in {seconds} seconds."
    return f"Too many requests. Try again in {math.ceil(seconds / MINUTE_SECONDS)} minutes."


def rate_limit(
    scope: str, limit_per_window: Callable[[], int], *, window_seconds: int = RATE_LIMIT_WINDOW_SECONDS
) -> Callable[..., Awaitable[None]]:
    """Build a route dependency for one named limit: `limit_per_window()` requests per client IP per window.

    `scope` names the limit and is part of the Redis key, so every limit counts on its own. The limit is read
    from settings on each request (tests and env changes need no restart of the limiter).
    """

    async def check(
        request: Request,
        limiter: Annotated[FixedWindowRateLimiter, Depends(get_rate_limiter)],
    ) -> None:
        try:
            result = await asyncio.wait_for(
                limiter.hit(scope, client_ip(request), limit=limit_per_window(), window_seconds=window_seconds),
                timeout=REDIS_TIMEOUT_SECONDS,
            )
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Rate limit %r not checked, Redis unavailable: %s", scope, type(exc).__name__)
            return
        if not result.allowed:
            seconds = result.retry_after_seconds
            raise AppError(
                "RATE_LIMITED",
                retry_message(seconds),
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                headers={"Retry-After": str(seconds)},
            )

    return check


RATE_LIMITED_RESPONSE = {status.HTTP_429_TOO_MANY_REQUESTS: {"description": "RATE_LIMITED, with a Retry-After header"}}
