"""Competitor screenshot text (plan section 22.6): POST /screenshots/competitor-jobs and the worker's report."""

import dataclasses
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.v1.deps import get_app_service
from app.api.v1.screenshots import REPORT_ADAPTER
from app.fetchers.base import Screenshots, StoreAppDetails
from app.fetchers.cache import JsonCache
from app.fetchers.service import AppService
from app.models import Job, Report
from app.ocr.fake import FakeOcrEngine
from app.schemas.screenshots import CompetitorScreenshotReport
from app.workers.screenshot_job import JobContext, run_screenshot_job
from tests.fakes import FakeJobQueue, FakeKeyValueRedis, MemoryStorage
from tests.images import image_bytes
from tests.store_fixtures import FakeAppStore
from tests.test_app_audit_api import CompetitorPlay
from tests.test_screenshot_job import FakeDownloader, _job

COMPETITOR_JOBS = "/api/v1/screenshots/competitor-jobs"
BODY = {"store": "play", "keyword": "sleep sounds", "device": "android", "excludeAppId": "p.mine"}


def _shot(package: str, index: int) -> str:
    return f"https://play-lh.googleusercontent.com/{package}-{index}"


class ScreenshotPlay(CompetitorPlay):
    """CompetitorPlay whose listings have 4 phone screenshots each ("p.four" has none; none at all if `bare`)."""

    bare = False

    async def app(self, package: str, *, country: str, lang: str) -> StoreAppDetails:
        details = await super().app(package, country=country, lang=lang)
        shots = () if self.bare or package == "p.four" else tuple(_shot(package, i) for i in range(1, 5))
        return dataclasses.replace(details, screenshots=Screenshots(android=shots))


@pytest.fixture
def play() -> ScreenshotPlay:
    return ScreenshotPlay()


@pytest.fixture
def client(tool_app: FastAPI, play: ScreenshotPlay, cache_redis: FakeKeyValueRedis) -> TestClient:
    service = AppService(FakeAppStore(), play, JsonCache(cache_redis))  # type: ignore[arg-type]
    tool_app.dependency_overrides[get_app_service] = lambda: service
    return TestClient(tool_app, raise_server_exceptions=False)


async def _stored_job(sessionmaker: async_sessionmaker[AsyncSession], job_id: str) -> Job:
    async with sessionmaker() as session:
        job = await session.get(Job, uuid.UUID(job_id))
    assert job is not None
    return job


async def test_job_takes_the_first_three_screenshots_of_the_top_apps(
    client: TestClient, job_queue: FakeJobQueue, db_sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    response = client.post(COMPETITOR_JOBS, json=BODY)

    assert response.status_code == 202, response.text
    created = response.json()
    assert created["total"] == 9  # ranks 1, 2, 4 with 3 each; p.four has no screenshots, p.broken fails
    assert job_queue.enqueued == [created["jobId"]]
    job = await _stored_job(db_sessionmaker, created["jobId"])
    assert job.type == "competitor_screenshots"
    stored = job.input_json
    assert [app["rank"] for app in stored["apps"]] == [1, 2, 4]
    # The Play fetcher asks for the large image size on each URL.
    urls = stored["apps"][0]["screenshotUrls"]
    assert [url.split("=")[0] for url in urls] == [_shot("p.one", i) for i in (1, 2, 3)]
    assert stored["skipped"] == 2
    assert (stored["keyword"], stored["device"], stored["country"]) == ("sleep sounds", "android", "us")


@pytest.mark.parametrize(
    ("change", "error_type"),
    [
        ({"device": "iphone"}, "device_store_mismatch"),
        ({"keyword": " "}, "target_keyword_length"),
        ({"language": "xx"}, None),
    ],
)
def test_invalid_requests_are_422(client: TestClient, change: dict[str, str], error_type: str | None) -> None:
    response = client.post(COMPETITOR_JOBS, json={**BODY, **change})
    assert response.status_code == 422
    if error_type:
        assert error_type in {d["type"] for d in response.json()["error"]["details"]}


def test_search_failure_is_502(client: TestClient, play: ScreenshotPlay) -> None:
    play.search_down = True
    response = client.post(COMPETITOR_JOBS, json=BODY)
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "STORE_UNAVAILABLE"


def test_no_screenshots_at_all_is_422(client: TestClient, play: ScreenshotPlay, job_queue: FakeJobQueue) -> None:
    play.bare = True
    response = client.post(COMPETITOR_JOBS, json=BODY)
    assert response.status_code == 422
    assert job_queue.enqueued == []
    assert response.json()["error"]["code"] == "NO_COMPETITORS"


async def test_worker_groups_the_screenshots_per_app(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage
) -> None:
    apps = [
        {
            "rank": rank,
            "app": {
                "store": "play",
                "appId": package,
                "title": title,
                "developer": "Dev",
                "iconUrl": "",
                "rating": None,
                "ratingCount": None,
                "url": f"u/{package}",
            },
            "screenshotUrls": [_shot(package, i) for i in (1, 2)],
        }
        for rank, package, title in [(1, "p.one", "White Noise"), (3, "p.three", "Baby Sleep")]
    ]
    stored = {
        "source": "competitors",
        "keyword": "sleep better",
        "store": "play",
        "country": "us",
        "device": "android",
        "language": "en",
        "apps": apps,
        "skipped": 1,
    }
    files = {
        url: image_bytes((600 + n, 1200)) for n, url in enumerate(u for app in apps for u in app["screenshotUrls"])
    }
    job_id = await _job(db_sessionmaker, stored, 4)
    context = JobContext(db_sessionmaker, memory_storage, FakeDownloader(files), lambda language: FakeOcrEngine())

    await run_screenshot_job(context, job_id)

    async with db_sessionmaker() as session:
        row = await session.get(Job, job_id)
        assert row is not None
        assert row.status == "done", row.error_message
        report_row = await session.get(Report, row.report_id)
    assert report_row is not None
    report = REPORT_ADAPTER.validate_python(report_row.result_json)
    assert isinstance(report, CompetitorScreenshotReport)
    assert [c.rank for c in report.competitors] == [1, 3]
    assert [[s.index for s in c.screenshots] for c in report.competitors] == [[1, 2], [1, 2]]
    assert all(s.caption_score is not None for c in report.competitors for s in c.screenshots)
    assert report.skipped == 1
    fields = {field for stat in report.keywords.one for field in stat.fields}
    assert fields <= {"app1", "app2"}
    assert fields
