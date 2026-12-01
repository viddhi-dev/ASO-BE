"""Tool 2 endpoints: upload one screenshot, start an OCR job (uploads or an app's store screenshots), poll it,
and publish the input rules for the UI."""

import asyncio
import uuid
from datetime import timedelta
from typing import Annotated

from fastapi import APIRouter, Body, Depends, Request, status
from pydantic import TypeAdapter
from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import UploadFile

from app.api.v1.apps import app_not_found, store_unavailable
from app.api.v1.deps import get_app_service, get_job_queue, get_object_storage
from app.audit.competitor_screenshots import competitor_job_input
from app.core.config import get_settings
from app.core.errors import AppError, validation_error
from app.core.rate_limit import HOUR_SECONDS, RATE_LIMITED_RESPONSE, rate_limit
from app.db.session import get_session
from app.fetchers.base import STORE_DEVICES, STORE_LABELS, AppNotFoundError, StoreUnavailableError
from app.fetchers.links import AppReference
from app.fetchers.service import AppService
from app.models import Job
from app.models.types import as_utc, utc_now
from app.ocr.languages import OCR_LANGUAGES
from app.schemas.apps import AppSummary
from app.schemas.keyword_density import LanguageOption
from app.schemas.screenshots import (
    MAX_SCREENSHOTS_PER_JOB,
    AnyScreenshotReport,
    AppJobRequest,
    CompetitorJobRequest,
    CompetitorScreenshotReport,
    JobError,
    JobProgress,
    ScreenshotConfigResponse,
    ScreenshotJobCreatedResponse,
    ScreenshotJobRequest,
    ScreenshotJobResponse,
    ScreenshotLimits,
    ScreenshotReport,
    ScreenshotUploadResponse,
    UploadJobRequest,
)
from app.screenshots.inputs import StoredAppJob
from app.screenshots.repository import (
    JOB_TYPE_COMPETITOR_SCREENSHOTS,
    add_screenshot,
    create_job,
    fail_job,
    find_uploads,
    get_job,
    get_report,
    retention_cutoff,
)
from app.storage.images import MAX_IMAGE_BYTES, MAX_SIDE_PX, MIN_SIDE_PX, CleanImage, ImageRejectedError, clean_image
from app.storage.objects import ObjectStorage, upload_key
from app.workers.queue import JOB_TIMEOUT_SECONDS, JobQueue

router = APIRouter(prefix="/screenshots", tags=["screenshots"])

uploads_rate_limit = rate_limit(
    "screenshot-uploads", lambda: get_settings().rate_limit_uploads_per_hour, window_seconds=HOUR_SECONDS
)
jobs_rate_limit = rate_limit(
    "screenshot-jobs", lambda: get_settings().rate_limit_ocr_jobs_per_hour, window_seconds=HOUR_SECONDS
)
job_status_rate_limit = rate_limit("screenshot-job-status", lambda: get_settings().rate_limit_job_status_per_min)
competitor_jobs_rate_limit = rate_limit(
    "screenshot-competitor-jobs",
    lambda: get_settings().rate_limit_competitor_jobs_per_hour,
    window_seconds=HOUR_SECONDS,
)

UPLOAD_FIELD = "file"
# The form may carry one file; a few extra parts are tolerated only so the check below can name the problem.
MAX_FORM_FILES = 3
MAX_FORM_FIELDS = 5
# Images decoded at once in this process: a 40-megapixel image peaks at about 320 MB while it is cleaned, and the
# API is sized at 1 GB with about 850 MB of language data. Requests over the limit wait on the event loop
# (an asyncio semaphore), not in the shared thread pool, where they would stall the keyword engine, storage
# calls and the Play scraper that run there too.
UPLOAD_DECODE_CONCURRENCY = 1
# A queued or running job older than this lost its worker (crash or restart): report it as timed out.
STALE_JOB_AFTER = timedelta(seconds=3 * JOB_TIMEOUT_SECONDS)
# Retry-After of a 503 QUEUE_BUSY: about one 10-image job.
QUEUE_BUSY_RETRY_AFTER_SECONDS = 30

# Swagger: the route reads the multipart body itself (exactly one file, checked by hand).
UPLOAD_OPENAPI = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": [UPLOAD_FIELD],
                    "properties": {UPLOAD_FIELD: {"type": "string", "format": "binary"}},
                }
            }
        },
    }
}

JobSession = Annotated[AsyncSession, Depends(get_session)]


def _job_not_found() -> AppError:
    return AppError("JOB_NOT_FOUND", "Job not found or expired", status_code=status.HTTP_404_NOT_FOUND)


# Module level is safe: since Python 3.10 an asyncio semaphore binds to the event loop on first use, not here.
_decode_slots = asyncio.Semaphore(UPLOAD_DECODE_CONCURRENCY)


async def _clean_limited(data: bytes) -> CleanImage:
    async with _decode_slots:
        return await asyncio.to_thread(clean_image, data)


async def _read_one_file(request: Request) -> bytes:
    """The bytes of the single file in field "file"; 413 above 10 MiB."""
    async with request.form(max_files=MAX_FORM_FILES, max_fields=MAX_FORM_FIELDS) as form:
        uploads = [value for value in form.getlist(UPLOAD_FIELD) if isinstance(value, UploadFile)]
        other_files = [
            key for key, value in form.multi_items() if isinstance(value, UploadFile) and key != UPLOAD_FIELD
        ]
        if not uploads:
            raise validation_error(
                ["body", UPLOAD_FIELD], "A file in the form field 'file' is required", "file_required"
            )
        if len(uploads) > 1 or other_files:
            raise validation_error(["body", UPLOAD_FIELD], "Send exactly one file per request", "too_many_files")
        data = await uploads[0].read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise AppError(
            "PAYLOAD_TOO_LARGE",
            f"The image is larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MB",
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
        )
    if not data:
        raise validation_error(["body", UPLOAD_FIELD], "The file is empty", "file_required")
    return data


@router.post(
    "/uploads",
    summary="Upload one screenshot (PNG, JPEG or WebP); it is checked, cleaned and stored for 7 days",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(uploads_rate_limit)],
    openapi_extra=UPLOAD_OPENAPI,
    responses={
        status.HTTP_413_CONTENT_TOO_LARGE: {"description": "PAYLOAD_TOO_LARGE: over 10 MiB"},
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {"description": "UNSUPPORTED_MEDIA_TYPE: not PNG, JPEG or WebP"},
        **RATE_LIMITED_RESPONSE,
    },
)
async def upload_screenshot(
    request: Request,
    session: JobSession,
    storage: Annotated[ObjectStorage, Depends(get_object_storage)],
) -> ScreenshotUploadResponse:
    data = await _read_one_file(request)
    try:
        clean = await _clean_limited(data)
    except ImageRejectedError as exc:
        if exc.reason == "unsupported_media_type":
            raise AppError(
                "UNSUPPORTED_MEDIA_TYPE", exc.message, status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
            ) from exc
        raise validation_error(["body", UPLOAD_FIELD], exc.message, exc.reason) from exc
    upload_id = uuid.uuid4()
    key = upload_key(str(upload_id), clean.extension)
    await storage.put(key, clean.data, content_type=clean.content_type)
    await add_screenshot(
        session,
        screenshot_id=upload_id,
        source="upload",
        storage_key=key,
        content_type=clean.content_type,
        width=clean.width,
        height=clean.height,
        size_bytes=len(clean.data),
    )
    return ScreenshotUploadResponse(
        upload_id=upload_id,
        width=clean.width,
        height=clean.height,
        bytes=len(clean.data),
        content_type=clean.content_type,
    )


async def _upload_job_input(session: AsyncSession, body: UploadJobRequest) -> tuple[dict[str, object], int]:
    rows = await find_uploads(session, body.upload_ids, since=retention_cutoff())
    missing = [index for index, upload_id in enumerate(body.upload_ids) if upload_id not in rows]
    if missing:
        raise AppError(
            "VALIDATION_ERROR",
            "Request validation failed",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            details=[
                {"loc": ["body", "uploadIds", index], "msg": "Upload not found or expired", "type": "upload_not_found"}
                for index in missing
            ],
        )
    stored = {
        "source": "upload",
        "uploadIds": [str(upload_id) for upload_id in body.upload_ids],
        "language": body.language,
        "targetKeywords": body.target_keywords,
    }
    return stored, len(body.upload_ids)


async def _app_job_input(service: AppService, body: AppJobRequest) -> tuple[dict[str, object], int]:
    ref = AppReference(body.store, "id" if body.store == "appStore" else "package", body.app_id)
    try:
        # Google Play localises screenshots by listing language (hl), not by country, so the job's language picks
        # them; the UI resolves its preview with the same lang, so both read one cached listing. The App Store
        # ignores lang (the storefront decides).
        details = await service.details(ref, country=body.country, lang=body.language)
    except AppNotFoundError as exc:
        raise app_not_found(body.store, body.country) from exc
    except StoreUnavailableError as exc:
        raise store_unavailable(body.store) from exc
    urls = list(details.screenshots.for_device(body.device))[:MAX_SCREENSHOTS_PER_JOB]
    if not urls:
        raise AppError(
            "NO_SCREENSHOTS",
            f"This app has no {body.device} screenshots in the {STORE_LABELS[body.store]} for "
            f"{body.country.upper()}. Pick another device, or upload the screenshots instead.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    stored = StoredAppJob(
        source="app",
        store=body.store,
        app_id=details.app_id,
        country=body.country,
        device=body.device,
        language=body.language,
        target_keywords=body.target_keywords,
        app=AppSummary.model_validate(details.summary(), from_attributes=True),
        screenshot_urls=urls,
    )
    return stored.model_dump(mode="json", by_alias=True), len(urls)


def _queue_unavailable() -> AppError:
    return AppError(
        "QUEUE_UNAVAILABLE",
        "Screenshot reading is not available right now. Try again in a minute.",
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
    )


async def _check_queue_room(queue: JobQueue) -> None:
    """503 QUEUE_BUSY before any store call or DB row when more jobs wait than the workers read in time."""
    try:
        depth = await queue.depth()
    except (RedisError, OSError) as exc:
        raise _queue_unavailable() from exc
    if depth >= get_settings().max_queued_screenshot_jobs:
        raise AppError(
            "QUEUE_BUSY",
            "Many screenshots are being read right now. Try again in a minute.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            headers={"Retry-After": str(QUEUE_BUSY_RETRY_AFTER_SECONDS)},
        )


@router.post(
    "/jobs",
    summary="Start an OCR job on uploaded screenshots or on an app's store screenshots",
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(jobs_rate_limit)],
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "APP_NOT_FOUND"},
        status.HTTP_502_BAD_GATEWAY: {"description": "STORE_UNAVAILABLE"},
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "QUEUE_BUSY: too many jobs waiting (Retry-After); QUEUE_UNAVAILABLE: could not be queued"
        },
        **RATE_LIMITED_RESPONSE,
    },
)
async def start_screenshot_job(
    body: Annotated[ScreenshotJobRequest, Body()],
    session: JobSession,
    service: Annotated[AppService, Depends(get_app_service)],
    queue: Annotated[JobQueue, Depends(get_job_queue)],
) -> ScreenshotJobCreatedResponse:
    await _check_queue_room(queue)
    if isinstance(body, UploadJobRequest):
        input_json, total = await _upload_job_input(session, body)
    else:
        input_json, total = await _app_job_input(service, body)
    job = await create_job(session, input_json=input_json, total=total)
    try:
        await queue.enqueue_screenshot_job(str(job.id))
    except (RedisError, OSError) as exc:
        await fail_job(session, job.id, code="QUEUE_UNAVAILABLE", message="The job could not be queued")
        raise _queue_unavailable() from exc
    return ScreenshotJobCreatedResponse(job_id=job.id, status="queued", total=total)


@router.post(
    "/competitor-jobs",
    summary="Start an OCR job on the first 3 screenshots of the top 5 apps for a keyword",
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(competitor_jobs_rate_limit)],
    responses={
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "NO_COMPETITORS: no top app has screenshots"},
        status.HTTP_502_BAD_GATEWAY: {"description": "STORE_UNAVAILABLE"},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "QUEUE_BUSY or QUEUE_UNAVAILABLE"},
        **RATE_LIMITED_RESPONSE,
    },
)
async def start_competitor_job(
    body: CompetitorJobRequest,
    session: JobSession,
    service: Annotated[AppService, Depends(get_app_service)],
    queue: Annotated[JobQueue, Depends(get_job_queue)],
) -> ScreenshotJobCreatedResponse:
    await _check_queue_room(queue)
    try:
        chosen = await competitor_job_input(
            service,
            store=body.store,
            keyword=body.keyword,
            country=body.country,
            language=body.language,
            device=body.device,
            exclude_app_id=body.exclude_app_id,
        )
    except StoreUnavailableError as exc:
        raise store_unavailable(body.store) from exc
    if chosen.total == 0:
        raise AppError(
            "NO_COMPETITORS",
            f'No top {STORE_LABELS[body.store]} app for "{body.keyword}" in {body.country.upper()} has '
            f"{body.device} screenshots. Try another keyword or country.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    job = await create_job(
        session,
        input_json=chosen.stored.model_dump(mode="json", by_alias=True),
        total=chosen.total,
        job_type=JOB_TYPE_COMPETITOR_SCREENSHOTS,
    )
    try:
        await queue.enqueue_screenshot_job(str(job.id))
    except (RedisError, OSError) as exc:
        await fail_job(session, job.id, code="QUEUE_UNAVAILABLE", message="The job could not be queued")
        raise _queue_unavailable() from exc
    return ScreenshotJobCreatedResponse(job_id=job.id, status="queued", total=chosen.total)


REPORT_ADAPTER: TypeAdapter[ScreenshotReport | CompetitorScreenshotReport] = TypeAdapter(AnyScreenshotReport)


async def _job_response(session: AsyncSession, job: Job) -> ScreenshotJobResponse:
    result = None
    if job.status == "done" and job.report_id is not None:
        report = await get_report(session, job.report_id)
        result = REPORT_ADAPTER.validate_python(report.result_json) if report else None
    status_value = job.status
    error = JobError(code=job.error_code, message=job.error_message or "") if job.error_code else None
    if status_value in {"queued", "running"} and as_utc(job.created_at) < utc_now() - STALE_JOB_AFTER:
        status_value = "failed"
        error = JobError(code="JOB_TIMEOUT", message="Reading the screenshots took too long. Try again.")
    return ScreenshotJobResponse(
        job_id=job.id,
        status=status_value,  # type: ignore[arg-type]  # the jobs.status check constraint holds these values
        progress=JobProgress(done=job.progress_done, total=job.progress_total),
        result=result,
        error=error,
        created_at=as_utc(job.created_at),
        finished_at=as_utc(job.finished_at) if job.finished_at else None,
    )


@router.get(
    "/jobs/{job_id}",
    summary="Status, progress and (when done) the report of an OCR job",
    dependencies=[Depends(job_status_rate_limit)],
    responses={status.HTTP_404_NOT_FOUND: {"description": "JOB_NOT_FOUND: unknown or expired"}},
)
async def get_screenshot_job(job_id: str, session: JobSession) -> ScreenshotJobResponse:
    try:
        parsed = uuid.UUID(job_id)
    except ValueError as exc:
        raise _job_not_found() from exc
    job = await get_job(session, parsed)
    if job is None or as_utc(job.created_at) < retention_cutoff():
        raise _job_not_found()
    return await _job_response(session, job)


@router.get("/config", summary="Supported OCR languages, upload limits and screenshot devices per store")
async def screenshot_config() -> ScreenshotConfigResponse:
    return ScreenshotConfigResponse(
        languages=[LanguageOption(code=code, name=name) for code, name in OCR_LANGUAGES.items()],
        limits=ScreenshotLimits(
            max_files=MAX_SCREENSHOTS_PER_JOB,
            max_file_bytes=MAX_IMAGE_BYTES,
            min_side_px=MIN_SIDE_PX,
            max_side_px=MAX_SIDE_PX,
        ),
        devices={store: list(devices) for store, devices in STORE_DEVICES.items()},
    )
