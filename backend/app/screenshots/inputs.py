"""What a screenshot job stores in jobs.input_json: the checked request, plus for an app job the app and the
screenshot URLs chosen when the job was created (so the worker never calls a store API)."""

from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from app.fetchers.base import Device, StoreName
from app.schemas.apps import AppSummary
from app.schemas.keyword_density import CamelModel


class StoredUploadJob(CamelModel):
    source: Literal["upload"]
    upload_ids: list[str]
    language: str
    target_keywords: list[str]


class StoredAppJob(CamelModel):
    source: Literal["app"]
    store: StoreName
    app_id: str
    country: str
    device: Device
    language: str
    target_keywords: list[str]
    app: AppSummary
    screenshot_urls: list[str]


class StoredCompetitorApp(CamelModel):
    rank: int
    app: AppSummary
    screenshot_urls: list[str]


class StoredCompetitorJob(CamelModel):
    """Competitor screenshot text (plan section 22.6): the apps and their first screenshots, chosen by the API."""

    source: Literal["competitors"]
    keyword: str
    store: StoreName
    country: str
    device: Device
    language: str
    apps: list[StoredCompetitorApp]
    skipped: int


type StoredJobInput = StoredUploadJob | StoredAppJob | StoredCompetitorJob

STORED_JOB_INPUT: TypeAdapter[StoredUploadJob | StoredAppJob | StoredCompetitorJob] = TypeAdapter(
    Annotated[StoredUploadJob | StoredAppJob | StoredCompetitorJob, Field(discriminator="source")]
)


def parse_job_input(data: object) -> StoredJobInput:
    return STORED_JOB_INPUT.validate_python(data)
