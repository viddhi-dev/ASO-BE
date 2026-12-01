"""The screenshot OCR job end to end with the fake engine: both sources, progress, partial and total failure,
internal errors and the daily clean-up. SQLite, in-memory storage and a fake downloader; no network."""

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from PIL import Image
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.fetchers.images import ImageDownloadError
from app.models import Job, Report, Screenshot
from app.models.types import utc_now
from app.ocr.engine import OcrLine
from app.ocr.fake import FakeOcrEngine
from app.schemas.screenshots import ScreenshotReport
from app.screenshots import repository
from app.screenshots.repository import add_screenshot, create_job, get_job
from app.storage.images import clean_image
from app.storage.objects import upload_key
from app.workers import screenshot_job
from app.workers.cleanup import cleanup_expired
from app.workers.screenshot_job import JobContext, run_screenshot_job
from tests.fakes import MemoryStorage
from tests.images import image_bytes

APP_SUMMARY = {
    "store": "appStore",
    "appId": "571800810",
    "title": "Calm",
    "developer": "Calm.com",
    "iconUrl": "https://is1-ssl.mzstatic.com/icon.png",
    "rating": 4.8,
    "ratingCount": 100,
    "url": "https://apps.apple.com/us/app/calm/id571800810",
}
GOOD_URL = "https://is1-ssl.mzstatic.com/image/thumb/a.png/4000x4000bb.png"
MISSING_URL = "https://is1-ssl.mzstatic.com/image/thumb/missing.png/4000x4000bb.png"
TINY_URL = "https://is1-ssl.mzstatic.com/image/thumb/tiny.png/4000x4000bb.png"


class FakeDownloader:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.requested: list[str] = []

    async def download(self, url: str) -> bytes:
        self.requested.append(url)
        if url not in self.files:
            raise ImageDownloadError("DOWNLOAD_FAILED", "The store answered HTTP 404 for this image")
        return self.files[url]


class FailingEngine:
    """Reads like the fake engine, but fails on images of one width (an engine bug on one screenshot)."""

    name = "failing"

    def __init__(self, fail_width: int) -> None:
        self.fail_width = fail_width

    def read(self, image: Image.Image) -> list[OcrLine]:
        if image.width == self.fail_width:
            raise RuntimeError("engine crashed")
        return FakeOcrEngine().read(image)


def _context(
    sessionmaker: async_sessionmaker[AsyncSession],
    storage: MemoryStorage,
    downloader: FakeDownloader | None = None,
    engine: Any = None,
) -> JobContext:
    return JobContext(
        sessionmaker=sessionmaker,
        storage=storage,
        downloader=downloader or FakeDownloader({}),
        engine_for=lambda language: engine or FakeOcrEngine(),
    )


async def _store_upload(
    sessionmaker: async_sessionmaker[AsyncSession], storage: MemoryStorage, size: tuple[int, int]
) -> str:
    clean = clean_image(image_bytes(size))
    upload_id = uuid.uuid4()
    key = upload_key(str(upload_id), clean.extension)
    await storage.put(key, clean.data, content_type=clean.content_type)
    async with sessionmaker() as session:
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
    return str(upload_id)


async def _job(sessionmaker: async_sessionmaker[AsyncSession], input_json: dict[str, Any], total: int) -> uuid.UUID:
    async with sessionmaker() as session:
        job = await create_job(session, input_json=input_json, total=total)
    return job.id


async def _finished(
    sessionmaker: async_sessionmaker[AsyncSession], job_id: uuid.UUID
) -> tuple[Job, ScreenshotReport | None]:
    async with sessionmaker() as session:
        job = await get_job(session, job_id)
        assert job is not None
        report = await session.get(Report, job.report_id) if job.report_id else None
    return job, ScreenshotReport.model_validate(report.result_json) if report else None


def _upload_input(ids: Sequence[str], targets: Sequence[str] = ()) -> dict[str, Any]:
    return {"source": "upload", "uploadIds": list(ids), "language": "en", "targetKeywords": list(targets)}


@pytest.fixture
def progress(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    seen: list[int] = []
    original = screenshot_job.set_progress

    async def record(session: AsyncSession, job_id: uuid.UUID, done: int) -> None:
        seen.append(done)
        await original(session, job_id, done)

    monkeypatch.setattr(screenshot_job, "set_progress", record)
    return seen


async def test_upload_job_reads_every_screenshot(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage, progress: list[int]
) -> None:
    ids = [await _store_upload(db_sessionmaker, memory_storage, (600 + index, 1200)) for index in range(3)]
    job_id = await _job(db_sessionmaker, _upload_input(ids, ["sleep better", "zzz"]), 3)

    await run_screenshot_job(_context(db_sessionmaker, memory_storage), job_id)

    job, report = await _finished(db_sessionmaker, job_id)
    assert (job.status, job.progress_done, job.progress_total, job.error_code) == ("done", 3, 3, None)
    assert job.started_at is not None
    assert job.finished_at is not None
    assert progress == [1, 2, 3]
    assert report is not None
    assert report.source == "upload"
    assert report.app is None
    assert report.device is None
    assert report.country is None
    assert [shot.index for shot in report.screenshots] == [1, 2, 3]
    assert [shot.upload_id for shot in report.screenshots] == ids
    assert all(shot.status == "done" and shot.caption and shot.source_url is None for shot in report.screenshots)
    assert report.screenshots[0].width == 600
    assert report.stats.processed == 3
    assert report.keywords.one  # captions went through the keyword engine
    assert {target.keyword for target in report.targets} == {"sleep better", "zzz"}


async def test_one_bad_screenshot_fails_alone(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage
) -> None:
    good = await _store_upload(db_sessionmaker, memory_storage, (600, 1200))
    crashing = await _store_upload(db_sessionmaker, memory_storage, (601, 1200))
    gone = await _store_upload(db_sessionmaker, memory_storage, (602, 1200))
    await memory_storage.delete([key for key in memory_storage.objects if gone in key])
    job_id = await _job(db_sessionmaker, _upload_input([good, crashing, gone]), 3)

    await run_screenshot_job(_context(db_sessionmaker, memory_storage, engine=FailingEngine(601)), job_id)

    job, report = await _finished(db_sessionmaker, job_id)
    assert job.status == "done"
    assert report is not None
    statuses = [(shot.status, shot.error.code if shot.error else None) for shot in report.screenshots]
    assert statuses == [("done", None), ("failed", "OCR_FAILED"), ("failed", "IMAGE_MISSING")]
    assert report.screenshots[1].width == 601  # decoded before OCR failed
    assert (report.stats.processed, report.stats.failed) == (1, 2)
    assert [warning.code for warning in report.warnings][:2] == ["SCREENSHOT_FAILED", "SCREENSHOT_FAILED"]


async def test_job_fails_when_every_screenshot_fails(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage
) -> None:
    job_id = await _job(db_sessionmaker, _upload_input([str(uuid.uuid4()), str(uuid.uuid4())]), 2)

    await run_screenshot_job(_context(db_sessionmaker, memory_storage), job_id)

    job, report = await _finished(db_sessionmaker, job_id)
    assert (job.status, job.error_code, job.progress_done) == ("failed", "ALL_SCREENSHOTS_FAILED", 2)
    assert job.error_message is not None
    assert job.error_message.startswith("None of the 2 screenshots could be read")
    assert report is None


async def test_app_job_downloads_validates_and_keeps_a_copy(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage
) -> None:
    downloader = FakeDownloader({GOOD_URL: image_bytes((1242, 2208)), TINY_URL: image_bytes((100, 100))})
    job_id = await _job(
        db_sessionmaker,
        {
            "source": "app",
            "store": "appStore",
            "appId": "571800810",
            "country": "gb",
            "device": "iphone",
            "language": "en",
            "targetKeywords": [],
            "app": APP_SUMMARY,
            "screenshotUrls": [GOOD_URL, MISSING_URL, TINY_URL],
        },
        3,
    )

    await run_screenshot_job(_context(db_sessionmaker, memory_storage, downloader), job_id)

    job, report = await _finished(db_sessionmaker, job_id)
    assert job.status == "done"
    assert report is not None
    assert (report.source, report.device, report.country) == ("app", "iphone", "gb")
    assert report.app is not None
    assert report.app.app_id == "571800810"
    assert [shot.source_url for shot in report.screenshots] == [GOOD_URL, MISSING_URL, TINY_URL]
    assert [shot.error.code if shot.error else None for shot in report.screenshots] == [
        None,
        "DOWNLOAD_FAILED",
        "IMAGE_INVALID",
    ]
    assert report.screenshots[2].error is not None
    assert "at least 200 px" in report.screenshots[2].error.message
    assert (report.screenshots[0].width, report.screenshots[0].height) == (1242, 2208)
    assert sorted(downloader.requested) == sorted([GOOD_URL, MISSING_URL, TINY_URL])
    # The cleaned store image is kept (for 7 days) like an upload.
    [key] = [key for key in memory_storage.objects if key.startswith("store/")]
    async with db_sessionmaker() as session:
        [row] = (await session.scalars(select(Screenshot))).all()
    assert (row.source, row.source_url, row.storage_key) == ("store", GOOD_URL, key)


async def test_storage_outage_does_not_fail_a_store_screenshot(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage
) -> None:
    memory_storage.fail_puts = True
    job_id = await _job(
        db_sessionmaker,
        {
            "source": "app",
            "store": "play",
            "appId": "com.calm.android",
            "country": "us",
            "device": "android",
            "language": "en",
            "targetKeywords": [],
            "app": {**APP_SUMMARY, "store": "play", "appId": "com.calm.android"},
            "screenshotUrls": [GOOD_URL],
        },
        1,
    )

    await run_screenshot_job(
        _context(db_sessionmaker, memory_storage, FakeDownloader({GOOD_URL: image_bytes((1080, 1920))})), job_id
    )

    job, _ = await _finished(db_sessionmaker, job_id)
    assert job.status == "done"


async def test_internal_error_fails_the_job(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage
) -> None:
    job_id = await _job(db_sessionmaker, {"source": "upload", "uploadIds": "not a list"}, 1)

    await run_screenshot_job(_context(db_sessionmaker, memory_storage), job_id)

    job, _ = await _finished(db_sessionmaker, job_id)
    assert (job.status, job.error_code) == ("failed", "INTERNAL_ERROR")


async def test_finished_or_unknown_jobs_are_skipped(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage
) -> None:
    job_id = await _job(db_sessionmaker, _upload_input([str(uuid.uuid4())]), 1)
    async with db_sessionmaker() as session:
        await session.execute(update(Job).values(status="done").where(Job.id == job_id))
        await session.commit()

    await run_screenshot_job(_context(db_sessionmaker, memory_storage), job_id)
    await run_screenshot_job(_context(db_sessionmaker, memory_storage), uuid.uuid4())

    job, _ = await _finished(db_sessionmaker, job_id)
    assert job.status == "done"
    assert job.started_at is None  # never restarted


async def test_engine_is_requested_for_the_job_language(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage
) -> None:
    upload = await _store_upload(db_sessionmaker, memory_storage, (600, 1200))
    job_id = await _job(db_sessionmaker, {**_upload_input([upload]), "language": "de"}, 1)
    requested: list[str] = []

    def engine_for(language: str) -> FakeOcrEngine:
        requested.append(language)
        return FakeOcrEngine()

    context = JobContext(db_sessionmaker, memory_storage, FakeDownloader({}), engine_for)
    await run_screenshot_job(context, job_id)

    assert requested == ["de"]


# --- clean-up --------------------------------------------------------------------------------------------


async def test_cleanup_deletes_rows_and_objects_older_than_seven_days(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage
) -> None:
    old_upload = await _store_upload(db_sessionmaker, memory_storage, (600, 1200))
    new_upload = await _store_upload(db_sessionmaker, memory_storage, (600, 1200))
    old_job = await _job(db_sessionmaker, _upload_input([old_upload]), 1)
    new_job = await _job(db_sessionmaker, _upload_input([new_upload]), 1)
    async with db_sessionmaker() as session:
        report = Report(tool="screenshot-text", input_json={}, result_json={}, created_at=utc_now() - timedelta(days=8))
        session.add(report)
        await session.flush()
        old = utc_now() - timedelta(days=repository.RETENTION_DAYS, minutes=1)
        await session.execute(update(Job).values(created_at=old, report_id=report.id).where(Job.id == old_job))
        await session.execute(update(Screenshot).values(created_at=old).where(Screenshot.id == uuid.UUID(old_upload)))
        await session.commit()
    old_key = next(key for key in memory_storage.objects if old_upload in key)
    memory_storage.modified[old_key] = datetime.now(UTC) - timedelta(days=8)
    orphan = "store/orphan.jpg"  # an object whose row was never written
    memory_storage.objects[orphan] = (b"x", "image/jpeg")
    memory_storage.modified[orphan] = datetime.now(UTC) - timedelta(days=9)

    counts = await cleanup_expired(db_sessionmaker, memory_storage)

    assert counts == {"jobs": 1, "reports": 1, "screenshots": 1, "objects": 2}
    assert set(memory_storage.objects) == {next(key for key in memory_storage.objects if new_upload in key)}
    async with db_sessionmaker() as session:
        assert [job.id for job in (await session.scalars(select(Job))).all()] == [new_job]
        assert [str(row.id) for row in (await session.scalars(select(Screenshot))).all()] == [new_upload]


# --- memory and failure isolation ------------------------------------------------------------------------


class CountingStorage(MemoryStorage):
    """Counts images read from storage but not yet OCR'd (CountingEngine.read lowers it)."""

    def __init__(self) -> None:
        super().__init__()
        self.held = 0
        self.max_held = 0

    async def get(self, key: str) -> bytes:
        data = await super().get(key)
        self.held += 1
        self.max_held = max(self.max_held, self.held)
        return data


class CountingEngine:
    name = "counting"

    def __init__(self, storage: CountingStorage) -> None:
        self.storage = storage

    def read(self, image: Image.Image) -> list[OcrLine]:
        self.storage.held -= 1
        return FakeOcrEngine().read(image)


async def test_ten_uploads_never_hold_more_than_the_look_ahead(
    db_sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    storage = CountingStorage()
    ids = [await _store_upload(db_sessionmaker, storage, (600 + index, 1200)) for index in range(10)]
    job_id = await _job(db_sessionmaker, _upload_input(ids), 10)

    await run_screenshot_job(_context(db_sessionmaker, storage, engine=CountingEngine(storage)), job_id)

    job, report = await _finished(db_sessionmaker, job_id)
    assert job.status == "done"
    assert report is not None
    assert [shot.width for shot in report.screenshots] == [600 + index for index in range(10)]
    assert storage.max_held == screenshot_job.LOAD_AHEAD + 1


class BrokenStorage(MemoryStorage):
    """get() fails like MinIO / R2 behind a timeout or a 5xx (not a missing object)."""

    async def get(self, key: str) -> bytes:
        from botocore.exceptions import EndpointConnectionError

        raise EndpointConnectionError(endpoint_url="http://minio-test:9000")


async def test_storage_errors_fail_only_their_screenshot(
    db_sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    storage = BrokenStorage()
    upload = await _store_upload(db_sessionmaker, storage, (600, 1200))
    job_id = await _job(db_sessionmaker, _upload_input([upload]), 1)

    await run_screenshot_job(_context(db_sessionmaker, storage), job_id)

    job, _ = await _finished(db_sessionmaker, job_id)
    assert (job.status, job.error_code) == ("failed", "ALL_SCREENSHOTS_FAILED")  # not INTERNAL_ERROR
    assert job.error_message is not None
    assert "could not be read" in job.error_message


class ExplodingDownloader(FakeDownloader):
    """Raises an error the downloader does not wrap (an httpx or IDNA bug surfacing as a plain exception)."""

    async def download(self, url: str) -> bytes:
        if url == MISSING_URL:
            raise UnicodeError("label empty or too long")
        return await super().download(url)


async def test_unexpected_load_errors_fail_only_their_screenshot(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage
) -> None:
    downloader = ExplodingDownloader({GOOD_URL: image_bytes((1242, 2208))})
    job_id = await _job(
        db_sessionmaker,
        {
            "source": "app",
            "store": "appStore",
            "appId": "571800810",
            "country": "us",
            "device": "iphone",
            "language": "en",
            "targetKeywords": [],
            "app": APP_SUMMARY,
            "screenshotUrls": [GOOD_URL, MISSING_URL],
        },
        2,
    )

    await run_screenshot_job(_context(db_sessionmaker, memory_storage, downloader), job_id)

    job, report = await _finished(db_sessionmaker, job_id)
    assert job.status == "done"
    assert report is not None
    assert [shot.error.code if shot.error else None for shot in report.screenshots] == [None, "LOAD_FAILED"]


async def test_db_error_while_keeping_the_store_copy_does_not_fail_the_screenshot(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy.exc import OperationalError

    async def broken(*args: object, **kwargs: object) -> None:
        raise OperationalError("INSERT", {}, Exception("database is locked"))

    monkeypatch.setattr(screenshot_job, "add_screenshot", broken)
    downloader = FakeDownloader({GOOD_URL: image_bytes((1242, 2208))})
    job_id = await _job(
        db_sessionmaker,
        {
            "source": "app",
            "store": "appStore",
            "appId": "571800810",
            "country": "us",
            "device": "iphone",
            "language": "en",
            "targetKeywords": [],
            "app": APP_SUMMARY,
            "screenshotUrls": [GOOD_URL],
        },
        1,
    )

    await run_screenshot_job(_context(db_sessionmaker, memory_storage, downloader), job_id)

    job, report = await _finished(db_sessionmaker, job_id)
    assert job.status == "done"
    assert report is not None
    assert report.screenshots[0].status == "done"


async def test_job_queued_past_the_ui_polling_timeout_is_skipped(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage
) -> None:
    from app.workers.queue import JOB_ABANDONED_AFTER_SECONDS

    upload = await _store_upload(db_sessionmaker, memory_storage, (600, 1200))
    job_id = await _job(db_sessionmaker, _upload_input([upload]), 1)
    async with db_sessionmaker() as session:
        old = utc_now() - timedelta(seconds=JOB_ABANDONED_AFTER_SECONDS + 1)
        await session.execute(update(Job).values(created_at=old).where(Job.id == job_id))
        await session.commit()
    storage = CountingStorage()
    storage.objects = memory_storage.objects

    await run_screenshot_job(_context(db_sessionmaker, storage), job_id)

    job, report = await _finished(db_sessionmaker, job_id)
    assert (job.status, job.error_code, report) == ("failed", "JOB_TIMEOUT", None)
    assert storage.max_held == 0  # nothing was loaded or read
