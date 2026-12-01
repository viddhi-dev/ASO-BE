"""Redis JSON cache for store data. Fails open: a Redis outage or a bad entry only means a cache miss."""

import asyncio
import json
import logging
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

SEARCH_TTL_SECONDS = 6 * 3600
DETAILS_TTL_SECONDS = 24 * 3600
# A subtitle page that failed is not asked again for this long (the next audit gets None quickly).
SUBTITLE_FAILURE_TTL_SECONDS = 15 * 60
# Same budget as the rate limiter: a slow Redis must never make a store call slower than a cache miss.
CACHE_TIMEOUT_SECONDS = 0.5
# Bump when the cached shape changes, so old entries are ignored instead of misread.
CACHE_KEY_PREFIX = "store-cache:v2"


class JsonCache:
    def __init__(self, redis: Redis, *, prefix: str = CACHE_KEY_PREFIX) -> None:
        self._redis = redis
        self._prefix = prefix

    def _key(self, key: str) -> str:
        return f"{self._prefix}:{key}"

    async def get(self, key: str) -> Any | None:
        """The cached JSON value, or None on a miss, an unreadable entry or a Redis problem."""
        try:
            raw = await asyncio.wait_for(self._redis.get(self._key(key)), timeout=CACHE_TIMEOUT_SECONDS)
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Store cache read skipped, Redis unavailable: %s", type(exc).__name__)
            return None
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except ValueError:
            logger.warning("Store cache entry %r is not valid JSON; ignoring it", key)
            return None

    async def set(self, key: str, value: Any, *, ttl_seconds: int) -> None:
        payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        try:
            await asyncio.wait_for(
                self._redis.set(self._key(key), payload, ex=ttl_seconds), timeout=CACHE_TIMEOUT_SECONDS
            )
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Store cache write skipped, Redis unavailable: %s", type(exc).__name__)
