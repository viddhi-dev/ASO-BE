"""In-memory test doubles for external services."""

from collections.abc import Sequence
from datetime import UTC, datetime
from types import TracebackType
from typing import Self

from botocore.exceptions import EndpointConnectionError
from redis.exceptions import ConnectionError as RedisConnectionError

from app.storage.objects import ObjectNotFoundError

FAKE_NOW = 1_000.0  # fixed clock for rate-limit tests: window 16 of 60 s, which ends at 1,020 s


class FakePipeline:
    """The two pipeline commands the rate limiter sends (INCR, EXPIRE), run in memory."""

    def __init__(self, redis: "FakeRedis") -> None:
        self._redis = redis
        self._commands: list[tuple[str, str, int]] = []

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self._commands.clear()

    def incr(self, key: str) -> Self:
        self._commands.append(("incr", key, 0))
        return self

    def expire(self, key: str, seconds: int) -> Self:
        self._commands.append(("expire", key, seconds))
        return self

    async def execute(self) -> list[int | bool]:
        if self._redis.down:
            raise RedisConnectionError("Error connecting to redis-test:6390")
        results: list[int | bool] = []
        for command, key, seconds in self._commands:
            if command == "incr":
                self._redis.counts[key] = self._redis.counts.get(key, 0) + 1
                results.append(self._redis.counts[key])
            else:
                self._redis.ttls[key] = seconds
                results.append(True)
        return results


class FakeRedis:
    """Stand-in for redis.asyncio.Redis; `down=True` makes every command fail like a refused connection."""

    def __init__(self, *, down: bool = False) -> None:
        self.down = down
        self.counts: dict[str, int] = {}
        self.ttls: dict[str, int] = {}

    def pipeline(self, transaction: bool = True) -> FakePipeline:
        assert transaction, "the counter and its expiry must be set atomically"
        return FakePipeline(self)


class FakeKeyValueRedis(FakeRedis):
    """FakeRedis plus GET / SET with expiry, for the store cache."""

    def __init__(self, *, down: bool = False) -> None:
        super().__init__(down=down)
        self.values: dict[str, str] = {}
        self.expiry: dict[str, int] = {}

    async def get(self, key: str) -> str | None:
        if self.down:
            raise RedisConnectionError("Error connecting to redis-test:6390")
        return self.values.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        if self.down:
            raise RedisConnectionError("Error connecting to redis-test:6390")
        self.values[key] = value
        if ex is not None:
            self.expiry[key] = ex
        return True

    async def incr(self, key: str) -> int:
        """Counter outside a pipeline (the AI daily budget)."""
        if self.down:
            raise RedisConnectionError("Error connecting to redis-test:6390")
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    async def expire(self, key: str, seconds: int) -> bool:
        if self.down:
            raise RedisConnectionError("Error connecting to redis-test:6390")
        self.ttls[key] = seconds
        return True


class MemoryStorage:
    """ObjectStorage in memory. `modified` holds each key's LastModified (aware UTC)."""

    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str]] = {}
        self.modified: dict[str, datetime] = {}
        self.fail_puts = False

    async def put(self, key: str, data: bytes, *, content_type: str) -> None:
        if self.fail_puts:
            raise EndpointConnectionError(endpoint_url="http://minio-test:9000")
        self.objects[key] = (data, content_type)
        self.modified[key] = datetime.now(UTC)

    async def get(self, key: str) -> bytes:
        if key not in self.objects:
            raise ObjectNotFoundError(key)
        return self.objects[key][0]

    async def delete(self, keys: Sequence[str]) -> None:
        for key in keys:
            self.objects.pop(key, None)
            self.modified.pop(key, None)

    async def list_older_than(self, prefix: str, cutoff: datetime) -> list[str]:
        return [key for key, when in self.modified.items() if key.startswith(prefix) and when < cutoff]


class FakeJobQueue:
    def __init__(self, *, down: bool = False, depth: int = 0) -> None:
        self.down = down
        self.queued = depth  # what depth() reports: jobs queued or running, set by the test (not its own jobs)
        self.enqueued: list[str] = []

    async def depth(self) -> int:
        if self.down:
            raise RedisConnectionError("Error connecting to redis-test:6390")
        return self.queued

    async def enqueue_screenshot_job(self, job_id: str) -> None:
        if self.down:
            raise RedisConnectionError("Error connecting to redis-test:6390")
        self.enqueued.append(job_id)
