"""Putting jobs on the arq queue, behind a small interface the API depends on (tests use a fake)."""

from typing import Protocol

from arq.connections import ArqRedis

SCREENSHOT_JOB_FUNCTION = "process_screenshot_job"
# arq cancels a job after this; a 10-image OCR job must finish well inside it (target < 15 s, plan section 11).
JOB_TIMEOUT_SECONDS = 300
# The UI stops polling a job after 2 minutes (JOB_POLL_TIMEOUT_MS in frontend/src/lib/screenshot-text/constants.ts).
# A job still queued after that has no one waiting for it: the worker fails it as JOB_TIMEOUT without reading it.
JOB_ABANDONED_AFTER_SECONDS = 120


class JobQueue(Protocol):
    async def enqueue_screenshot_job(self, job_id: str) -> None: ...

    async def depth(self) -> int:
        """Jobs queued or running (arq keeps a job in its queue until it finishes)."""
        ...


class ArqJobQueue:
    def __init__(self, redis: ArqRedis) -> None:
        self._redis = redis

    async def enqueue_screenshot_job(self, job_id: str) -> None:
        # The job id doubles as arq's job id: enqueueing the same job twice runs it once.
        await self._redis.enqueue_job(SCREENSHOT_JOB_FUNCTION, job_id, _job_id=job_id)

    async def depth(self) -> int:
        return int(await self._redis.zcard(self._redis.default_queue_name))
