"""/api/v1/screenshots: uploads, job creation for both sources (every 422), job status, config. SQLite, an
in-memory object store and a fake queue stand in for Postgres, MinIO and arq."""

import asyncio
import uuid
from datetime import timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models import Job
from app.models.types import utc_now
from app.screenshots.repository import fail_job, finish_job, get_job, mark_running, set_progress
from app.storage.images import MAX_IMAGE_BYTES
from tests.fakes import FakeJobQueue, MemoryStorage
from tests.images import animated, image_bytes, jpeg_with_metadata, png_header_only
from tests.store_fixtures import CALM_ID, CALM_PACKAGE, FakeAppStore, FakePlay

UPLOADS = "/api/v1/screenshots/uploads"
JOBS = "/api/v1/screenshots/jobs"
CONFIG = "/api/v1/screenshots/config"


def _types(body: dict[str, Any]) -> list[str]:
    return [detail["type"] for detail in body["error"]["details"]]


def _upload(client: TestClient, data: bytes, name: str = "shot.png", mime: str = "image/png") -> Any:
    return client.post(UPLOADS, files={"file": (name, data, mime)})


def _upload_id(client: TestClient) -> str:
    response = _upload(client, image_bytes((600, 1200)))
    assert response.status_code == 201
    return str(response.json()["uploadId"])


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


# --- uploads ---------------------------------------------------------------------------------------------


def test_upload_png_is_stored(tool_client: TestClient, memory_storage: MemoryStorage) -> None:
    response = _upload(tool_client, image_bytes((600, 1200)))

    assert response.status_code == 201
    body = response.json()
    assert set(body) == {"uploadId", "width", "height", "bytes", "contentType"}
    assert (body["width"], body["height"], body["contentType"]) == (600, 1200, "image/png")
    uuid.UUID(body["uploadId"])
    key = f"uploads/{body['uploadId']}.png"
    data, content_type = memory_storage.objects[key]
    assert (len(data), content_type) == (body["bytes"], "image/png")


@pytest.mark.parametrize(("fmt", "mime"), [("JPEG", "image/jpeg"), ("WEBP", "image/webp")])
def test_upload_jpeg_and_webp_are_stored_as_jpeg(
    tool_client: TestClient, memory_storage: MemoryStorage, fmt: str, mime: str
) -> None:
    response = _upload(tool_client, image_bytes(fmt=fmt), name="shot", mime=mime)

    assert response.status_code == 201
    assert response.json()["contentType"] == "image/jpeg"
    assert next(iter(memory_storage.objects)).endswith(".jpg")


def test_upload_applies_exif_orientation(tool_client: TestClient) -> None:
    response = _upload(tool_client, jpeg_with_metadata((300, 240)), name="a.jpg", mime="image/jpeg")

    assert (response.json()["width"], response.json()["height"]) == (240, 300)


def test_upload_wrong_magic_with_png_name_is_415(tool_client: TestClient, memory_storage: MemoryStorage) -> None:
    response = _upload(tool_client, b"GIF89a" + b"\x00" * 300, name="shot.png", mime="image/png")

    assert response.status_code == 415
    assert response.json() == {
        "error": {"code": "UNSUPPORTED_MEDIA_TYPE", "message": "Only PNG, JPEG and WebP images are supported"}
    }
    assert memory_storage.objects == {}


@pytest.mark.parametrize(
    ("data", "expected_type"),
    [
        (animated("PNG"), "image_animated"),
        (image_bytes((100, 800)), "image_too_small"),
        (image_bytes((8001, 300), mode="L", color=0), "image_too_large"),
        (png_header_only(7000, 7000), "image_too_large"),
        (image_bytes()[:80], "image_unreadable"),
    ],
)
def test_upload_rejections(tool_client: TestClient, data: bytes, expected_type: str) -> None:
    response = _upload(tool_client, data)

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert body["error"]["details"][0]["loc"] == ["body", "file"]
    assert _types(body) == [expected_type]


def test_upload_needs_a_file(tool_client: TestClient) -> None:
    no_form = tool_client.post(UPLOADS, json={"file": "x"})
    wrong_field = tool_client.post(UPLOADS, files={"image": ("a.png", image_bytes(), "image/png")})
    text_field = tool_client.post(UPLOADS, data={"file": "not a file"})
    empty = _upload(tool_client, b"")

    for response in (no_form, wrong_field, text_field, empty):
        assert response.status_code == 422
        assert _types(response.json()) == ["file_required"]


def test_upload_rejects_extra_files_in_other_fields(tool_client: TestClient) -> None:
    data = image_bytes()
    response = tool_client.post(
        UPLOADS, files=[("file", ("a.png", data, "image/png")), ("other", ("b.png", data, "image/png"))]
    )

    assert _types(response.json()) == ["too_many_files"]


def test_upload_takes_exactly_one_file(tool_client: TestClient) -> None:
    data = image_bytes()
    response = tool_client.post(
        UPLOADS, files=[("file", ("a.png", data, "image/png")), ("file", ("b.png", data, "image/png"))]
    )

    assert response.status_code == 422
    assert _types(response.json()) == ["too_many_files"]


def test_upload_over_10_mib_is_413(tool_client: TestClient, memory_storage: MemoryStorage) -> None:
    # A valid PNG start, then padding: above 10 MiB but below the route's 11 MiB body cap.
    data = image_bytes() + b"\x00" * (MAX_IMAGE_BYTES + 1)

    response = _upload(tool_client, data)

    assert response.status_code == 413
    assert response.json() == {"error": {"code": "PAYLOAD_TOO_LARGE", "message": "The image is larger than 10 MB"}}
    assert memory_storage.objects == {}


def test_upload_is_rate_limited_per_hour(tool_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "rate_limit_uploads_per_hour", 1)
    assert _upload(tool_client, image_bytes()).status_code == 201

    response = _upload(tool_client, image_bytes())

    assert response.status_code == 429
    assert response.json()["error"]["code"] == "RATE_LIMITED"
    assert int(response.headers["Retry-After"]) > 60  # the hour window, not the minute one


# --- jobs: uploads ---------------------------------------------------------------------------------------


def test_upload_job_is_queued(
    tool_client: TestClient, job_queue: FakeJobQueue, db_sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    ids = [_upload_id(tool_client) for _ in range(2)]

    response = tool_client.post(
        JOBS, json={"source": "upload", "uploadIds": ids, "targetKeywords": ["Sleep", "sleep", " calm  app "]}
    )

    assert response.status_code == 202
    body = response.json()
    assert set(body) == {"jobId", "status", "total"}
    assert (body["status"], body["total"]) == ("queued", 2)
    assert job_queue.enqueued == [body["jobId"]]

    async def stored() -> Job | None:
        async with db_sessionmaker() as session:
            return await get_job(session, uuid.UUID(body["jobId"]))

    job = _run(stored())
    assert job is not None
    assert job.input_json == {
        "source": "upload",
        "uploadIds": ids,
        "language": "en",
        "targetKeywords": ["Sleep", "calm app"],  # Phase 1 rules: cleaned, repeats dropped case-insensitively
    }


@pytest.mark.parametrize(
    ("payload", "expected_type"),
    [
        ({"source": "upload", "uploadIds": []}, "too_short"),
        ({"source": "upload", "uploadIds": [str(uuid.uuid4()) for _ in range(11)]}, "too_long"),
        ({"source": "upload", "uploadIds": ["not-a-uuid"]}, "uuid_parsing"),
        ({"source": "upload", "uploadIds": [str(uuid.UUID(int=1))] * 2}, "upload_ids_not_unique"),
        ({"source": "upload", "uploadIds": [str(uuid.uuid4())], "language": "ja"}, "language_not_supported_yet"),
        ({"source": "upload", "uploadIds": [str(uuid.uuid4())], "language": "zh"}, "language_not_supported_yet"),
        ({"source": "upload", "uploadIds": [str(uuid.uuid4())], "language": "xx"}, "language_unsupported"),
        ({"source": "upload", "uploadIds": [str(uuid.uuid4())], "targetKeywords": ["x" * 51]}, "target_keyword_length"),
        ({"source": "upload", "uploadIds": [str(uuid.uuid4())], "targetKeywords": ["k"] * 11}, "too_long"),
        ({"source": "upload", "uploadIds": [str(uuid.uuid4())], "extra": True}, "extra_forbidden"),
        ({"source": "files", "uploadIds": []}, "union_tag_invalid"),
        ({"uploadIds": []}, "union_tag_not_found"),
        ({"source": "app", "store": "appStore", "appId": CALM_ID, "device": "android"}, "device_store_mismatch"),
        ({"source": "app", "store": "play", "appId": CALM_PACKAGE, "device": "iphone"}, "device_store_mismatch"),
        ({"source": "app", "store": "play", "appId": CALM_PACKAGE, "device": "ipad"}, "device_store_mismatch"),
        ({"source": "app", "store": "appStore", "appId": "com.calm.calmapp", "device": "iphone"}, "invalid_app_id"),
        ({"source": "app", "store": "play", "appId": "571800810", "device": "android"}, "invalid_app_id"),
        (
            {"source": "app", "store": "play", "appId": CALM_PACKAGE, "device": "android", "country": "x"},
            "country_unsupported",
        ),
        ({"source": "app", "store": "play", "appId": CALM_PACKAGE}, "missing"),
    ],
)
def test_job_validation(
    tool_client: TestClient, job_queue: FakeJobQueue, payload: dict[str, Any], expected_type: str
) -> None:
    response = tool_client.post(JOBS, json=payload)

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert expected_type in _types(body)
    assert job_queue.enqueued == []


def test_unknown_upload_ids_are_422_with_their_positions(tool_client: TestClient, job_queue: FakeJobQueue) -> None:
    known = _upload_id(tool_client)
    unknown = str(uuid.uuid4())

    response = tool_client.post(JOBS, json={"source": "upload", "uploadIds": [known, unknown]})

    assert response.status_code == 422
    assert response.json()["error"]["details"] == [
        {"loc": ["body", "uploadIds", 1], "msg": "Upload not found or expired", "type": "upload_not_found"}
    ]
    assert job_queue.enqueued == []


def test_expired_upload_is_not_found(
    tool_client: TestClient, db_sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    from sqlalchemy import update

    from app.models import Screenshot

    upload_id = _upload_id(tool_client)

    async def age() -> None:
        async with db_sessionmaker() as session:
            await session.execute(
                update(Screenshot)
                .values(created_at=utc_now() - timedelta(days=8))
                .where(Screenshot.id == uuid.UUID(upload_id))
            )
            await session.commit()

    _run(age())
    response = tool_client.post(JOBS, json={"source": "upload", "uploadIds": [upload_id]})

    assert _types(response.json()) == ["upload_not_found"]


def test_queue_down_is_503_and_the_job_is_failed(tool_client: TestClient, job_queue: FakeJobQueue) -> None:
    job_queue.down = True

    response = tool_client.post(JOBS, json={"source": "upload", "uploadIds": [_upload_id(tool_client)]})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "QUEUE_UNAVAILABLE"


def test_enqueue_failure_fails_the_stored_job(
    tool_client: TestClient,
    job_queue: FakeJobQueue,
    db_sessionmaker: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upload_id = _upload_id(tool_client)

    async def room() -> int:
        return 0  # the depth check passes; Redis drops right after

    monkeypatch.setattr(job_queue, "depth", room)
    job_queue.down = True

    response = tool_client.post(JOBS, json={"source": "upload", "uploadIds": [upload_id]})

    async def jobs() -> list[Job]:
        async with db_sessionmaker() as session:
            return list((await session.scalars(select(Job))).all())

    assert (response.status_code, response.json()["error"]["code"]) == (503, "QUEUE_UNAVAILABLE")
    [job] = _run(jobs())
    assert (job.status, job.error_code) == ("failed", "QUEUE_UNAVAILABLE")


def test_full_queue_is_503_queue_busy_before_any_work(
    tool_client: TestClient,
    job_queue: FakeJobQueue,
    fake_app_store: FakeAppStore,
    db_sessionmaker: async_sessionmaker[AsyncSession],
) -> None:
    from app.core.config import get_settings

    job_queue.queued = get_settings().max_queued_screenshot_jobs

    response = tool_client.post(JOBS, json={"source": "app", "store": "appStore", "appId": CALM_ID, "device": "iphone"})

    async def jobs() -> list[Job]:
        async with db_sessionmaker() as session:
            return list((await session.scalars(select(Job))).all())

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "QUEUE_BUSY"
    assert response.headers["retry-after"] == "30"
    assert fake_app_store.calls == []  # no store call
    assert _run(jobs()) == []  # no job row
    assert job_queue.enqueued == []

    job_queue.queued -= 1
    assert (
        tool_client.post(
            JOBS, json={"source": "app", "store": "appStore", "appId": CALM_ID, "device": "iphone"}
        ).status_code
        == 202
    )


def test_jobs_are_rate_limited_per_hour(tool_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import get_settings

    upload_id = _upload_id(tool_client)
    monkeypatch.setattr(get_settings(), "rate_limit_ocr_jobs_per_hour", 1)
    payload = {"source": "upload", "uploadIds": [upload_id]}

    assert tool_client.post(JOBS, json=payload).status_code == 202
    response = tool_client.post(JOBS, json=payload)

    assert response.status_code == 429
    assert response.json()["error"]["message"].endswith("minutes.")


# --- jobs: app -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("store", "app_id", "device", "expected"),
    [("appStore", CALM_ID, "iphone", 6), ("appStore", CALM_ID, "ipad", 6), ("play", CALM_PACKAGE, "android", 10)],
)
def test_app_job_takes_the_first_ten_screenshots(
    tool_client: TestClient,
    db_sessionmaker: async_sessionmaker[AsyncSession],
    store: str,
    app_id: str,
    device: str,
    expected: int,
) -> None:
    response = tool_client.post(
        JOBS,
        json={"source": "app", "store": store, "appId": app_id, "country": "GB", "device": device, "language": "en"},
    )

    assert response.status_code == 202
    assert response.json()["total"] == expected

    async def stored() -> Job | None:
        async with db_sessionmaker() as session:
            return await get_job(session, uuid.UUID(response.json()["jobId"]))

    job = _run(stored())
    assert job is not None
    data = job.input_json
    assert (data["source"], data["store"], data["appId"], data["country"], data["device"]) == (
        "app",
        store,
        app_id,
        "gb",
        device,
    )
    assert len(data["screenshotUrls"]) == expected
    assert data["app"]["appId"] == app_id
    assert set(data["app"]) == {"store", "appId", "title", "developer", "iconUrl", "rating", "ratingCount", "url"}


def test_play_job_reads_the_listing_in_the_job_language(
    tool_client: TestClient, fake_play: FakePlay, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Google Play localises screenshots by hl, not by country: a Portuguese job must not read the English set.
    langs: list[str] = []
    original = fake_play.app

    async def record(package: str, *, country: str, lang: str) -> Any:
        langs.append(lang)
        return await original(package, country=country, lang=lang)

    monkeypatch.setattr(fake_play, "app", record)

    response = tool_client.post(
        JOBS,
        json={
            "source": "app",
            "store": "play",
            "appId": CALM_PACKAGE,
            "country": "br",
            "device": "android",
            "language": "pt",
        },
    )

    assert response.status_code == 202
    assert langs == ["pt"]


def test_app_without_screenshots_for_the_device(
    tool_client: TestClient, fake_app_store: FakeAppStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    from app.fetchers.base import Screenshots

    original = fake_app_store.lookup_id

    async def no_ipad(app_id: str, *, country: str, lang: str) -> Any:
        details = await original(app_id, country=country, lang=lang)
        return dataclasses.replace(details, screenshots=Screenshots(iphone=details.screenshots.iphone))

    monkeypatch.setattr(fake_app_store, "lookup_id", no_ipad)

    response = tool_client.post(JOBS, json={"source": "app", "store": "appStore", "appId": CALM_ID, "device": "ipad"})

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "NO_SCREENSHOTS"
    assert "upload the screenshots instead" in error["message"]


def test_app_job_unknown_app_and_store_down(tool_client: TestClient, fake_app_store: FakeAppStore) -> None:
    missing = tool_client.post(JOBS, json={"source": "app", "store": "appStore", "appId": "1", "device": "iphone"})
    fake_app_store.unavailable = True
    down = tool_client.post(JOBS, json={"source": "app", "store": "appStore", "appId": CALM_ID, "device": "iphone"})

    assert (missing.status_code, missing.json()["error"]["code"]) == (404, "APP_NOT_FOUND")
    assert (down.status_code, down.json()["error"]["code"]) == (502, "STORE_UNAVAILABLE")


# --- job status ------------------------------------------------------------------------------------------


def _queued_job(client: TestClient) -> str:
    response = client.post(JOBS, json={"source": "upload", "uploadIds": [_upload_id(client)]})
    return str(response.json()["jobId"])


def test_job_status_queued_running_done(
    tool_client: TestClient, db_sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    job_id = _queued_job(tool_client)

    queued = tool_client.get(f"{JOBS}/{job_id}").json()
    assert set(queued) == {"jobId", "status", "progress", "result", "error", "createdAt", "finishedAt"}
    assert (queued["status"], queued["progress"], queued["result"], queued["error"]) == (
        "queued",
        {"done": 0, "total": 1},
        None,
        None,
    )
    assert queued["createdAt"].endswith("Z")
    assert queued["finishedAt"] is None

    async def run_and_finish() -> None:
        async with db_sessionmaker() as session:
            await mark_running(session, uuid.UUID(job_id))
            await set_progress(session, uuid.UUID(job_id), 1)

    _run(run_and_finish())
    running = tool_client.get(f"{JOBS}/{job_id}").json()
    assert (running["status"], running["progress"]["done"]) == ("running", 1)

    from app.screenshots.report import ScreenshotOutcome, build_report

    report = build_report([ScreenshotOutcome(1, None, "u", 10, 10)], source="upload", language="en")

    async def finish() -> None:
        async with db_sessionmaker() as session:
            await finish_job(
                session,
                uuid.UUID(job_id),
                result_json=report.model_dump(mode="json", by_alias=True),
                input_json={},
                store=None,
                country=None,
            )

    _run(finish())
    done = tool_client.get(f"{JOBS}/{job_id}").json()
    assert done["status"] == "done"
    assert done["finishedAt"] is not None
    result = done["result"]
    assert set(result) == {
        "source",
        "app",
        "device",
        "country",
        "language",
        "screenshots",
        "stats",
        "keywords",
        "targets",
        "warnings",
    }
    assert set(result["keywords"]) == {"1", "2", "3"}
    assert result["stats"] == {
        "screenshots": 1,
        "processed": 0,
        "failed": 1,
        "withCaption": 0,
        "captionWords": 0,
        "averageConfidence": None,
        "averageCaptionScore": None,
    }


def test_failed_job_status_carries_the_error(
    tool_client: TestClient, db_sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    job_id = _queued_job(tool_client)

    async def fail() -> None:
        async with db_sessionmaker() as session:
            await fail_job(session, uuid.UUID(job_id), code="ALL_SCREENSHOTS_FAILED", message="None could be read")

    _run(fail())
    body = tool_client.get(f"{JOBS}/{job_id}").json()

    assert body["status"] == "failed"
    assert body["error"] == {"code": "ALL_SCREENSHOTS_FAILED", "message": "None could be read"}
    assert body["result"] is None


def test_stale_job_reads_as_timed_out(
    tool_client: TestClient, db_sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    from sqlalchemy import update

    job_id = _queued_job(tool_client)

    async def age(days: float) -> None:
        async with db_sessionmaker() as session:
            await session.execute(
                update(Job).values(created_at=utc_now() - timedelta(days=days)).where(Job.id == uuid.UUID(job_id))
            )
            await session.commit()

    _run(age(0.5))
    stale = tool_client.get(f"{JOBS}/{job_id}").json()
    assert (stale["status"], stale["error"]["code"]) == ("failed", "JOB_TIMEOUT")

    _run(age(8))  # past the 7-day retention: gone
    assert tool_client.get(f"{JOBS}/{job_id}").status_code == 404


@pytest.mark.parametrize("job_id", [str(uuid.uuid4()), "not-a-uuid"])
def test_unknown_job_is_404(tool_client: TestClient, job_id: str) -> None:
    response = tool_client.get(f"{JOBS}/{job_id}")

    assert response.status_code == 404
    assert response.json() == {"error": {"code": "JOB_NOT_FOUND", "message": "Job not found or expired"}}


# --- config ----------------------------------------------------------------------------------------------


def test_config_is_exact(tool_client: TestClient) -> None:
    response = tool_client.get(CONFIG)

    assert response.status_code == 200
    assert response.json() == {
        "languages": [
            {"code": "en", "name": "English"},
            {"code": "es", "name": "Spanish"},
            {"code": "pt", "name": "Portuguese"},
            {"code": "fr", "name": "French"},
            {"code": "de", "name": "German"},
            {"code": "it", "name": "Italian"},
            {"code": "nl", "name": "Dutch"},
            {"code": "tr", "name": "Turkish"},
            {"code": "id", "name": "Indonesian"},
            {"code": "ru", "name": "Russian"},
            {"code": "hi", "name": "Hindi"},
            {"code": "ar", "name": "Arabic"},
        ],
        "limits": {"maxFiles": 10, "maxFileBytes": 10_485_760, "minSidePx": 200, "maxSidePx": 8000},
        "devices": {"appStore": ["iphone", "ipad"], "play": ["android"]},
    }
