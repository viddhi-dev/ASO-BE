"""The screenshot OCR job: load each image, OCR it, split the layout, build and save the report.

One bad image fails alone (its result says why); the job fails only when every image fails, or on an
internal error. Progress is saved after every image, so the UI can show "Reading screenshot 3 of 10".
OCR runs one image at a time (it is CPU-bound) while at most LOAD_AHEAD next images load. A decoded image is
let go as soon as it is read, so a job never holds more than LOAD_AHEAD + 1 images: ten 40-megapixel uploads
decoded at once would be about 1.6 GB of pixels, more than the worker's memory limit.
"""

import asyncio
import dataclasses
import io
import logging
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Literal, Protocol

from botocore.exceptions import BotoCoreError, ClientError
from PIL import Image, UnidentifiedImageError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.ai.base import AIError, ImagePart
from app.ai.prompts import image_text_request
from app.ai.service import AIService
from app.fetchers.images import ImageDownloadError
from app.models.types import as_utc, utc_now
from app.ocr.engine import OCREngine
from app.ocr.layout import LayoutLine, ScreenshotText, brand_words
from app.ocr.thresholds import LOW_CONFIDENCE_THRESHOLD
from app.schemas.screenshots import LineRole
from app.screenshots.inputs import StoredAppJob, StoredCompetitorJob, StoredJobInput, parse_job_input
from app.screenshots.report import CompetitorOutcomes, ScreenshotOutcome, build_competitor_report, build_report
from app.screenshots.repository import (
    add_screenshot,
    fail_job,
    find_uploads,
    finish_job,
    mark_running,
    retention_cutoff,
    set_progress,
)
from app.storage.images import CleanImage, ImageRejectedError, clean_image, decode_clean
from app.storage.objects import ObjectNotFoundError, ObjectStorage, store_image_key
from app.workers.ocr_step import read_screenshot
from app.workers.queue import JOB_ABANDONED_AFTER_SECONDS

logger = logging.getLogger(__name__)

# Images loaded (downloaded or read from storage and decoded) ahead of the one being read. A download takes
# about as long as one OCR pass, so two ahead keep the OCR busy; more would only hold more pixels in memory.
LOAD_AHEAD = 2
# AI vision fallback image: long side and JPEG quality (a caption stays sharp; the upload stays small).
AI_IMAGE_MAX_SIDE = 1280
AI_IMAGE_JPEG_QUALITY = 85

type EngineFactory = Callable[[str], OCREngine]


class ImageDownloader(Protocol):
    async def download(self, url: str) -> bytes: ...


@dataclass(frozen=True, slots=True)
class JobContext:
    sessionmaker: async_sessionmaker[AsyncSession]
    storage: ObjectStorage
    downloader: ImageDownloader
    engine_for: EngineFactory  # language -> engine, created on first use
    # AI vision fallback (plan section 22.3): re-reads up to ai_vision_max weak screenshots per job.
    ai: AIService | None = None
    ai_vision_max: int = 0


@dataclass(slots=True)
class _AiBudget:
    left: int


class ScreenshotFailedError(Exception):
    """One screenshot cannot be read; `code` and `message` go into its result."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class _Item:
    index: int
    upload_id: str | None
    source_url: str | None
    load: Callable[[], Awaitable[Image.Image]]  # started only when the item comes within LOAD_AHEAD of the OCR
    # Competitor jobs: which app (position in the job's list), its own brand words, and the index within the app.
    group: int = 0
    brand: str | None = None
    local_index: int = 0


async def _decode_upload(ctx: JobContext, storage_key: str | None) -> Image.Image:
    missing = ScreenshotFailedError("IMAGE_MISSING", "The uploaded image has expired or was deleted. Upload it again.")
    if storage_key is None:
        raise missing
    try:
        data = await ctx.storage.get(storage_key)
    except ObjectNotFoundError as exc:
        raise missing from exc
    except (BotoCoreError, ClientError) as exc:  # a storage outage or timeout fails this image only
        logger.warning("Stored upload not read: %s", type(exc).__name__)
        raise ScreenshotFailedError("DOWNLOAD_FAILED", "The uploaded image could not be read. Try again.") from exc
    try:
        return await asyncio.to_thread(decode_clean, data)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ScreenshotFailedError("IMAGE_INVALID", "The stored image could not be decoded") from exc


async def _keep_store_copy(ctx: JobContext, url: str, clean: CleanImage) -> None:
    """Store the cleaned store image (deleted with everything else after 7 days). OCR goes on without it."""
    screenshot_id = uuid.uuid4()
    key = store_image_key(str(screenshot_id), clean.extension)
    try:
        await ctx.storage.put(key, clean.data, content_type=clean.content_type)
        async with ctx.sessionmaker() as session:
            await add_screenshot(
                session,
                screenshot_id=screenshot_id,
                source="store",
                storage_key=key,
                source_url=url,
                content_type=clean.content_type,
                width=clean.width,
                height=clean.height,
                size_bytes=len(clean.data),
            )
    except (BotoCoreError, ClientError, SQLAlchemyError) as exc:  # best effort: OCR does not need the copy
        logger.warning("Store screenshot copy not saved: %s", type(exc).__name__)


async def _download(ctx: JobContext, url: str) -> Image.Image:
    try:
        data = await ctx.downloader.download(url)
    except ImageDownloadError as exc:
        raise ScreenshotFailedError(exc.code, exc.message) from exc
    try:
        clean = await asyncio.to_thread(clean_image, data)
    except ImageRejectedError as exc:
        raise ScreenshotFailedError("IMAGE_INVALID", exc.message) from exc
    await _keep_store_copy(ctx, url, clean)
    return clean.image


async def _items(ctx: JobContext, spec: StoredJobInput) -> list[_Item]:
    if isinstance(spec, StoredCompetitorJob):
        items: list[_Item] = []
        for group, competitor in enumerate(spec.apps):
            brand = brand_words(competitor.app.title, competitor.app.app_id if spec.store == "play" else None)
            for local, url in enumerate(competitor.screenshot_urls, start=1):
                items.append(_Item(len(items) + 1, None, url, lambda url=url: _download(ctx, url), group, brand, local))
        return items
    if isinstance(spec, StoredAppJob):
        return [
            _Item(index, None, url, lambda url=url: _download(ctx, url))
            for index, url in enumerate(spec.screenshot_urls, start=1)
        ]
    ids = [uuid.UUID(value) for value in spec.upload_ids]
    async with ctx.sessionmaker() as session:
        rows = await find_uploads(session, ids, since=retention_cutoff())
    items: list[_Item] = []
    for index, upload_id in enumerate(ids, start=1):
        key = rows[upload_id].storage_key if upload_id in rows else None
        items.append(_Item(index, str(upload_id), None, lambda key=key: _decode_upload(ctx, key)))
    return items


def _weak(text: ScreenshotText) -> bool:
    """OCR found no headline, or read the caption with low confidence: worth an AI second reading."""
    return not text.headline or (text.confidence is not None and text.confidence < LOW_CONFIDENCE_THRESHOLD)


def _jpeg_for_ai(image: Image.Image) -> bytes:
    """A smaller JPEG copy: enough to read a caption, fewer bytes and tokens to send."""
    copy = image.convert("RGB")
    copy.thumbnail((AI_IMAGE_MAX_SIDE, AI_IMAGE_MAX_SIDE))
    buffer = io.BytesIO()
    copy.save(buffer, format="JPEG", quality=AI_IMAGE_JPEG_QUALITY)
    return buffer.getvalue()


def _norm(value: str) -> str:
    return " ".join(value.casefold().split())


def apply_ai_text(text: ScreenshotText, headline: str, subheadline: str) -> ScreenshotText:
    """The OCR result with the AI's caption. Lines keep their boxes; a line's role changes only where its text is
    part of the AI headline or subheadline, and former caption lines that are in neither become UI text."""
    head, sub = _norm(headline), _norm(subheadline)
    lines: list[LayoutLine] = []
    for line in text.lines:
        own = _norm(line.text)
        if own and own in head:
            role: LineRole = "headline"
        elif own and sub and own in sub:
            role = "subheadline"
        elif line.role in {"headline", "subheadline"}:
            role = "ui"
        else:
            role = line.role
        lines.append(dataclasses.replace(line, role=role))
    caption = "\n".join(part for part in (headline, subheadline) if part)
    ui_text = [line.text for line in lines if line.role == "ui"]
    return dataclasses.replace(
        text, headline=headline, subheadline=subheadline, caption=caption, ui_text=ui_text, lines=lines, confidence=None
    )


async def _ai_reread(ai: AIService, image: Image.Image, language: str) -> tuple[str, str] | None:
    """(headline, subheadline) from the AI, or None when it failed or found no caption. Never raises."""
    try:
        data = await asyncio.to_thread(_jpeg_for_ai, image)
        answer = await ai.generate_json(image_text_request(ImagePart(data, "image/jpeg"), language=language))
    except AIError as exc:  # quota, provider or network: keep the OCR text
        logger.info("AI vision fallback skipped: %s", exc)
        return None
    except Exception as exc:  # a third-party failure must never fail the screenshot
        logger.warning("AI vision fallback failed: %s", type(exc).__name__)
        return None
    headline = answer.get("headline")
    subheadline = answer.get("subheadline")
    if not isinstance(headline, str) or not headline.strip():
        return None
    return headline.strip(), subheadline.strip() if isinstance(subheadline, str) else ""


async def _process(
    item: _Item,
    load: asyncio.Task[Image.Image],
    engine: OCREngine,
    language: str,
    brand: str | None,
    ai: AIService | None = None,
    budget: _AiBudget | None = None,
) -> ScreenshotOutcome:
    try:
        image = await load
    except ScreenshotFailedError as exc:
        return ScreenshotOutcome(
            item.index, item.source_url, item.upload_id, error_code=exc.code, error_message=exc.message
        )
    except Exception as exc:  # any other load error (a library or database error) fails this image only
        logger.warning("Loading screenshot %d failed: %s", item.index, type(exc).__name__)
        return ScreenshotOutcome(
            item.index,
            item.source_url,
            item.upload_id,
            error_code="LOAD_FAILED",
            error_message="This screenshot could not be loaded",
        )
    try:
        text = await asyncio.to_thread(read_screenshot, engine, image, language, brand)
    except Exception as exc:  # third-party OCR engine: any failure stays with this one image
        logger.warning("OCR failed on screenshot %d: %s", item.index, type(exc).__name__)
        return ScreenshotOutcome(
            item.index,
            item.source_url,
            item.upload_id,
            image.width,
            image.height,
            error_code="OCR_FAILED",
            error_message="The text of this screenshot could not be read",
        )
    source: Literal["ocr", "ai"] = "ocr"
    if ai is not None and budget is not None and budget.left > 0 and _weak(text):
        budget.left -= 1
        reread = await _ai_reread(ai, image, language)
        if reread is not None:
            text = apply_ai_text(text, *reread)
            source = "ai"
    return ScreenshotOutcome(
        item.index, item.source_url, item.upload_id, image.width, image.height, text, text_source=source
    )


def _brand(spec: StoredJobInput) -> str | None:
    """The app's brand words for an app job (its logo is never caption text); uploads have no known brand."""
    if not isinstance(spec, StoredAppJob):
        return None
    return brand_words(spec.app.title, spec.app.app_id if spec.store == "play" else None)


async def _fail(ctx: JobContext, job_id: uuid.UUID, code: str, message: str) -> None:
    async with ctx.sessionmaker() as session:
        await fail_job(session, job_id, code=code, message=message)


async def _run(ctx: JobContext, job_id: uuid.UUID, raw_input: dict[str, object]) -> None:
    spec = parse_job_input(raw_input)
    engine = await asyncio.to_thread(ctx.engine_for, spec.language)  # a real engine loads its models once
    brand = _brand(spec)
    items = await _items(ctx, spec)
    ai = ctx.ai if ctx.ai is not None and ctx.ai.enabled else None
    budget = _AiBudget(ctx.ai_vision_max)
    loads: deque[asyncio.Task[Image.Image]] = deque()
    started = 0
    outcomes: list[ScreenshotOutcome] = []
    try:
        for position, item in enumerate(items):
            # The image read now plus at most LOAD_AHEAD next ones are loading or loaded, never more.
            while started < min(len(items), position + 1 + LOAD_AHEAD):
                loads.append(asyncio.create_task(items[started].load()))
                started += 1
            load = loads.popleft()
            item_brand = item.brand if item.brand is not None else brand
            outcomes.append(await _process(item, load, engine, spec.language, item_brand, ai, budget))
            del load  # the finished task holds the decoded image: let it go before the next one starts
            async with ctx.sessionmaker() as session:
                await set_progress(session, job_id, len(outcomes))
    finally:
        for pending in loads:  # only after an error: nothing may keep loading for a job that has stopped
            pending.cancel()

    if all(outcome.text is None for outcome in outcomes):
        first = outcomes[0].error_message if outcomes else "no screenshots"
        message = f"None of the {len(outcomes)} screenshots could be read. Screenshot 1: {first}"
        await _fail(ctx, job_id, "ALL_SCREENSHOTS_FAILED", message)
        return

    if isinstance(spec, StoredCompetitorJob):
        await _finish_competitors(ctx, job_id, spec, items, outcomes, raw_input)
        return

    app_job = spec if isinstance(spec, StoredAppJob) else None
    country = app_job.country if app_job else None
    # The keyword engine is CPU work too (and loads this language's dictionary on first use).
    report = await asyncio.to_thread(
        build_report,
        outcomes,
        source="app" if app_job else "upload",
        language=spec.language,
        target_keywords=spec.target_keywords,
        app=app_job.app if app_job else None,
        device=app_job.device if app_job else None,
        country=country,
    )
    async with ctx.sessionmaker() as session:
        await finish_job(
            session,
            job_id,
            result_json=report.model_dump(mode="json", by_alias=True),
            input_json=raw_input,
            store=app_job.store if app_job else None,
            country=country,
        )


async def _finish_competitors(
    ctx: JobContext,
    job_id: uuid.UUID,
    spec: StoredCompetitorJob,
    items: list[_Item],
    outcomes: list[ScreenshotOutcome],
    raw_input: dict[str, object],
) -> None:
    """Group the outcomes per app (each app's screenshots numbered 1..3 again) and save the competitor report."""
    groups = [
        CompetitorOutcomes(
            rank=competitor.rank,
            app=competitor.app,
            outcomes=[
                dataclasses.replace(outcome, index=item.local_index)
                for item, outcome in zip(items, outcomes, strict=True)
                if item.group == position
            ],
        )
        for position, competitor in enumerate(spec.apps)
    ]
    report = await asyncio.to_thread(
        build_competitor_report,
        groups,
        keyword=spec.keyword,
        store=spec.store,
        device=spec.device,
        country=spec.country,
        language=spec.language,
        skipped=spec.skipped,
    )
    async with ctx.sessionmaker() as session:
        await finish_job(
            session,
            job_id,
            result_json=report.model_dump(mode="json", by_alias=True),
            input_json=raw_input,
            store=spec.store,
            country=spec.country,
        )


async def run_screenshot_job(ctx: JobContext, job_id: uuid.UUID) -> None:
    async with ctx.sessionmaker() as session:
        job = await mark_running(session, job_id)
        if job is None:
            logger.info("Screenshot job %s is finished or gone; nothing to do", job_id)
            return
        raw_input = dict(job.input_json)
        abandoned = as_utc(job.created_at) < utc_now() - timedelta(seconds=JOB_ABANDONED_AFTER_SECONDS)
    if abandoned:  # the UI stopped polling: reading it now would only delay the jobs behind it
        logger.info("Screenshot job %s waited too long in the queue; skipped", job_id)
        await _fail(ctx, job_id, "JOB_TIMEOUT", "The job waited too long to start. Try again.")
        return
    try:
        await _run(ctx, job_id, raw_input)
    except asyncio.CancelledError:  # arq's job_timeout cancels the task
        await asyncio.shield(
            _fail(ctx, job_id, "JOB_TIMEOUT", "Reading the screenshots took too long. Try again with fewer.")
        )
        raise
    except Exception:  # the job must end as "failed", never stay "running"; the traceback goes to the log
        logger.exception("Screenshot job %s failed", job_id)
        await _fail(ctx, job_id, "INTERNAL_ERROR", "Something went wrong while reading the screenshots. Try again.")
