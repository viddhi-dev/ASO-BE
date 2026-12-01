"""arq worker wiring (no Redis connection is made)."""

import pytest

from app.engine import lemmatize, warmup
from app.workers import worker
from app.workers.queue import JOB_TIMEOUT_SECONDS, SCREENSHOT_JOB_FUNCTION, ArqJobQueue
from app.workers.screenshot_job import JobContext
from app.workers.worker import (
    REDIS_CONNECT_TIMEOUT_SECONDS,
    WorkerSettings,
    cleanup_expired_data,
    ping,
    process_screenshot_job,
    shutdown,
    startup,
)


async def test_ping_task_returns_pong() -> None:
    assert await ping({}) == "pong"


def test_worker_settings_registers_ping_and_reads_redis_url() -> None:
    # conftest.py sets REDIS_URL=redis://redis-test:6390/3; arq's own defaults are localhost:6379/0.
    assert ping in WorkerSettings.functions
    assert WorkerSettings.redis_settings.host == "redis-test"
    assert WorkerSettings.redis_settings.port == 6390
    assert WorkerSettings.redis_settings.database == 3
    assert WorkerSettings.redis_settings.conn_timeout == REDIS_CONNECT_TIMEOUT_SECONDS


def test_worker_runs_the_screenshot_job_and_the_daily_cleanup() -> None:
    assert process_screenshot_job.__name__ == SCREENSHOT_JOB_FUNCTION  # the name the API enqueues
    [cron_job] = WorkerSettings.cron_jobs
    assert cron_job.coroutine is cleanup_expired_data
    assert (cron_job.hour, cron_job.minute) == ({worker.CLEANUP_HOUR}, {worker.CLEANUP_MINUTE})
    assert WorkerSettings.max_jobs == 2  # WORKER_MAX_JOBS default; OCR itself runs one image at a time
    assert WorkerSettings.job_timeout == JOB_TIMEOUT_SECONDS


async def test_startup_builds_the_job_context_without_loading_language_data(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden() -> None:
        raise AssertionError("the worker must load language data lazily, per job language")

    monkeypatch.setattr(warmup, "warm_up_engine", forbidden)
    monkeypatch.setattr(lemmatize, "preload_lemmatizers", forbidden)
    ctx: dict[str, object] = {}

    await startup(ctx)
    try:
        context = ctx["job_context"]
        assert isinstance(context, JobContext)
        assert context.engine_for("en").name == "fake"
    finally:
        await shutdown(ctx)


async def test_queue_enqueues_with_the_job_id_as_arq_id() -> None:
    calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    class FakeArq:
        async def enqueue_job(self, function: str, *args: object, **kwargs: object) -> None:
            calls.append((function, args, kwargs))

    await ArqJobQueue(FakeArq()).enqueue_screenshot_job("job-1")  # type: ignore[arg-type]  # duck-typed ArqRedis

    assert calls == [(SCREENSHOT_JOB_FUNCTION, ("job-1",), {"_job_id": "job-1"})]


def test_screenshot_job_is_tried_once() -> None:
    # A job that runs the worker out of memory must not kill it again on arq's retries.
    [registered] = [item for item in WorkerSettings.functions if getattr(item, "name", None) == SCREENSHOT_JOB_FUNCTION]
    assert registered.max_tries == worker.SCREENSHOT_JOB_MAX_TRIES == 1
    assert registered.coroutine is process_screenshot_job


async def test_queue_depth_counts_arq_queue_entries() -> None:
    class FakeArq:
        default_queue_name = "arq:queue"

        async def zcard(self, name: str) -> int:
            assert name == "arq:queue"
            return 4

    assert await ArqJobQueue(FakeArq()).depth() == 4  # type: ignore[arg-type]  # duck-typed ArqRedis
