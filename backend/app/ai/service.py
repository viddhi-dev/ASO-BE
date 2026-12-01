"""AI calls with the shared guards (plan section 22.1): on/off switch, 24 h cache of identical requests, and a
global daily budget so the free tier is never exceeded."""

import asyncio
import hashlib
import json
import logging
from datetime import UTC, datetime
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.ai.base import AIError, AIProvider, AIQuotaError, AIRequest
from app.ai.fake import FakeProvider
from app.ai.gemini import GeminiProvider, create_gemini_client
from app.core.config import Settings
from app.fetchers.cache import JsonCache

logger = logging.getLogger(__name__)

AI_CACHE_PREFIX = "ai-cache:v1"
AI_CACHE_TTL_SECONDS = 24 * 3600
AI_CALLS_KEY_PREFIX = "ai-calls"
# The daily counter outlives its day a little, so a clock edge never resets it early.
AI_CALLS_KEY_TTL_SECONDS = 2 * 24 * 3600
REDIS_TIMEOUT_SECONDS = 0.5


def create_ai_provider(settings: Settings) -> AIProvider | None:
    """The configured provider, or None while AI is off (no key, or AI_PROVIDER=none)."""
    if not settings.ai_enabled:
        return None
    if settings.ai_provider == "fake":
        return FakeProvider()
    client = create_gemini_client(settings.gemini_api_base_url, settings.ai_timeout_seconds)
    return GeminiProvider(
        client, api_key=settings.gemini_api_key.get_secret_value().strip(), model=settings.gemini_model
    )


def request_key(provider: str, request: AIRequest) -> str:
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            [provider, request.system, request.prompt, request.schema, request.temperature],
            ensure_ascii=False,
            sort_keys=True,
        ).encode()
    )
    if request.image is not None:
        digest.update(request.image.mime_type.encode())
        digest.update(request.image.data)
    return digest.hexdigest()


class AIService:
    def __init__(self, provider: AIProvider | None, redis: Redis, *, max_calls_per_day: int) -> None:
        self._provider = provider
        self._redis = redis
        self._cache = JsonCache(redis, prefix=AI_CACHE_PREFIX)
        self._max_calls_per_day = max_calls_per_day

    @property
    def enabled(self) -> bool:
        return self._provider is not None

    async def _count_call(self) -> None:
        """Count one real model call against today's budget. Redis trouble skips the check (fails open)."""
        key = f"{AI_CALLS_KEY_PREFIX}:{datetime.now(UTC):%Y-%m-%d}"
        try:
            async with asyncio.timeout(REDIS_TIMEOUT_SECONDS):
                calls = await self._redis.incr(key)
                if calls == 1:
                    await self._redis.expire(key, AI_CALLS_KEY_TTL_SECONDS)
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("AI daily budget not checked, Redis unavailable: %s", type(exc).__name__)
            return
        if calls > self._max_calls_per_day:
            raise AIQuotaError("The daily AI budget is used up")

    async def generate_json(self, request: AIRequest) -> dict[str, Any]:
        """The provider's answer, from the cache when the same request was answered in the last 24 h."""
        if self._provider is None:
            raise AIError("AI is not enabled")
        key = request_key(self._provider.name, request)
        cached = await self._cache.get(key)
        if isinstance(cached, dict):
            return cached
        await self._count_call()
        answer = await self._provider.generate_json(request)
        await self._cache.set(key, answer, ttl_seconds=AI_CACHE_TTL_SECONDS)
        return answer

    async def aclose(self) -> None:
        if self._provider is not None:
            await self._provider.aclose()
