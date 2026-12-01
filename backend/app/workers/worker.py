"""arq worker entrypoint. Run with: arq app.workers.worker.WorkerSettings

Startup opens lazy clients only. It does not load language data or OCR models: the keyword engine loads a
language's dictionary on first use, and each OCR engine is created per language on first use, so the worker
holds only the languages its jobs ask for (the API, which serves all of them, preloads instead).
"""

import dataclasses
import logging
import uuid
from typing import Any, ClassVar

from arq import cron, func
from arq.connections import RedisSettings
from redis.asyncio import Redis

from app.ai.service import AIService, create_ai_provider
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import create_engine, create_sessionmaker
from app.fetchers.images import StoreImageDownloader, create_download_client
from app.ocr.engine import get_ocr_engine
from app.storage.objects import S3ObjectStorage
from app.storage.s3 import create_s3_client
from app.workers.cleanup import cleanup_expired
from app.workers.queue import JOB_TIMEOUT_SECONDS
from app.workers.screenshot_job import JobContext, run_screenshot_job

logger = logging.getLogger(__name__)

KEEP_RESULT_SECONDS = 600  # arq's own copy; the report lives in the reports table
# Daily clean-up time (worker clock, UTC in the container): a quiet hour.
CLEANUP_HOUR = 3
CLEANUP_MINUTE = 17
# arq's default 1 s connect timeout is too tight on a busy dev host: one slow connect while the worker polls the
# queue ends the worker process (arq does not retry there), so allow a few seconds.
REDIS_CONNECT_TIMEOUT_SECONDS = 5


async def ping(ctx: dict[str, Any]) -> str:
    """Smoke-test job: proves the API -> Redis -> worker round trip."""
    return "pong"


async def process_screenshot_job(ctx: dict[str, Any], job_id: str) -> None:
    await run_screenshot_job(ctx["job_context"], uuid.UUID(job_id))


async def cleanup_expired_data(ctx: dict[str, Any]) -> dict[str, int]:
    job_context: JobContext = ctx["job_context"]
    return await cleanup_expired(job_context.sessionmaker, job_context.storage)


async def startup(ctx: dict[str, Any]) -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    logging.getLogger("arq").propagate = False  # arq has its own handler; avoid duplicate lines
    engine = create_engine(settings)
    download_client = create_download_client()
    ctx["db_engine"] = engine
    ctx["download_client"] = download_client
    # arq's own Redis connection carries the AI cache and the daily AI budget (shared with the API). Outside arq
    # (tests) a lazy client of our own stands in; it connects only on first use.
    redis = ctx.get("redis")
    if redis is None:
        redis = ctx["ai_redis"] = Redis.from_url(settings.redis_url)
    ai_service = AIService(create_ai_provider(settings), redis, max_calls_per_day=settings.ai_max_calls_per_day)
    ctx["ai_service"] = ai_service
    ctx["job_context"] = JobContext(
        sessionmaker=create_sessionmaker(engine),
        storage=S3ObjectStorage(create_s3_client(settings), settings.s3_bucket),
        downloader=StoreImageDownloader(download_client),
        engine_for=lambda language: get_ocr_engine(settings.ocr_engine, language),
        ai=ai_service,
        ai_vision_max=settings.ai_vision_max_per_job,
    )
    logger.info("Worker started (env=%s, ocr=%s, ai=%s)", settings.app_env, settings.ocr_engine, ai_service.enabled)


async def shutdown(ctx: dict[str, Any]) -> None:
    if "download_client" in ctx:
        await ctx["download_client"].aclose()
    if "ai_service" in ctx:
        await ctx["ai_service"].aclose()
    if "ai_redis" in ctx:
        await ctx["ai_redis"].aclose()
    if "db_engine" in ctx:
        await ctx["db_engine"].dispose()
    logger.info("Worker stopped")


# One try only: arq re-runs a job whose worker died, and a job that runs the worker out of memory would kill it
# again on every try (and every other job running beside it). After a crash the job's row stays "running" until
# GET /screenshots/jobs reports it as JOB_TIMEOUT.
SCREENSHOT_JOB_MAX_TRIES = 1


class WorkerSettings:
    functions: ClassVar[list[Any]] = [ping, func(process_screenshot_job, max_tries=SCREENSHOT_JOB_MAX_TRIES)]
    cron_jobs: ClassVar[list[Any]] = [
        cron(cleanup_expired_data, hour={CLEANUP_HOUR}, minute={CLEANUP_MINUTE}, run_at_startup=False)
    ]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = dataclasses.replace(
        RedisSettings.from_dsn(get_settings().redis_url), conn_timeout=REDIS_CONNECT_TIMEOUT_SECONDS
    )
    # OCR runs one image at a time per process (app/ocr/rapid.py); a second job overlaps only its downloads.
    max_jobs = get_settings().worker_max_jobs
    job_timeout = JOB_TIMEOUT_SECONDS
    keep_result = KEEP_RESULT_SECONDS
