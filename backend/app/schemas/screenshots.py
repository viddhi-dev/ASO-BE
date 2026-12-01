"""Request and response models for /api/v1/screenshots (uploads, OCR jobs, the report, config). camelCase JSON."""

import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, ValidationInfo, field_validator
from pydantic_core import PydanticCustomError

from app.engine.languages import PLANNED_LANGUAGES, SUPPORTED_LANGUAGES
from app.engine.normalize import fold, normalize_text
from app.fetchers.base import Device, StoreName
from app.fetchers.countries import DEFAULT_COUNTRY
from app.fetchers.links import is_valid_app_id
from app.ocr.languages import DEFAULT_OCR_LANGUAGE, OCR_LANGUAGES
from app.schemas.apps import AppSummary, Country
from app.schemas.keyword_density import (
    MAX_LANGUAGE_CODE_CHARS,
    MAX_TARGETS,
    CamelModel,
    KeywordTables,
    LanguageOption,
    StrictCamelModel,
    TargetKeyword,
)

MAX_SCREENSHOTS_PER_JOB = 10
MAX_APP_ID_CHARS = 255

type JobStatus = Literal["queued", "running", "done", "failed"]
type ScreenshotStatus = Literal["done", "failed"]
type LineRole = Literal["headline", "subheadline", "ui"]
type Severity = Literal["high", "medium", "low"]
type ScreenshotWarningCode = Literal[
    "SCREENSHOT_FAILED", "SCREENSHOT_NO_TEXT", "LOW_CONFIDENCE", "TARGET_MISSING", "TARGET_NOT_IN_FIRST_THREE"
]


def _ocr_language(value: object) -> object:
    if not isinstance(value, str):
        return value  # the str type check reports it
    code = value.strip().lower()
    if len(code) > MAX_LANGUAGE_CODE_CHARS:  # never echo a huge value back in the error message
        raise PydanticCustomError("language_unsupported", "Unsupported language")
    if code in OCR_LANGUAGES:
        return code
    if code in SUPPORTED_LANGUAGES or code in PLANNED_LANGUAGES:
        raise PydanticCustomError(
            "language_not_supported_yet", "Screenshot text in '{language}' is not supported yet", {"language": code}
        )
    raise PydanticCustomError("language_unsupported", "Unsupported language '{language}'", {"language": code})


OcrLanguage = Annotated[str, BeforeValidator(_ocr_language)]


def dedupe_keywords(keywords: list[str], language: str) -> list[str]:
    """Drop case-insensitive repeats (with the language's case rules), keeping the first spelling (Phase 1)."""
    seen: set[str] = set()
    unique: list[str] = []
    for keyword in keywords:
        folded = fold(normalize_text(keyword, language))
        if folded not in seen:
            seen.add(folded)
            unique.append(keyword)
    return unique


# --- Requests --------------------------------------------------------------------------------------------


class _JobOptions(StrictCamelModel):
    # Field order matters: target_keywords reads language when it removes repeats.
    language: OcrLanguage = DEFAULT_OCR_LANGUAGE
    target_keywords: list[TargetKeyword] = Field(default_factory=list, max_length=MAX_TARGETS)

    @field_validator("target_keywords")
    @classmethod
    def _dedupe_targets(cls, value: list[str], info: ValidationInfo) -> list[str]:
        return dedupe_keywords(value, info.data.get("language", DEFAULT_OCR_LANGUAGE))


class UploadJobRequest(_JobOptions):
    source: Literal["upload"]
    upload_ids: list[uuid.UUID] = Field(min_length=1, max_length=MAX_SCREENSHOTS_PER_JOB)

    @field_validator("upload_ids")
    @classmethod
    def _unique(cls, value: list[uuid.UUID]) -> list[uuid.UUID]:
        if len(set(value)) != len(value):
            raise PydanticCustomError("upload_ids_not_unique", "Each upload can be in a job only once")
        return value


class AppJobRequest(_JobOptions):
    source: Literal["app"]
    store: StoreName
    app_id: str = Field(min_length=1, max_length=MAX_APP_ID_CHARS)
    country: Country = DEFAULT_COUNTRY
    device: Device

    @field_validator("app_id")
    @classmethod
    def _app_id_shape(cls, value: str, info: ValidationInfo) -> str:
        store = info.data.get("store")
        if store is not None and not is_valid_app_id(store, value.strip()):
            raise PydanticCustomError(
                "invalid_app_id", "appId must be the App Store numeric ID or the Google Play package name"
            )
        return value.strip()

    @field_validator("device")
    @classmethod
    def _device_matches_store(cls, value: Device, info: ValidationInfo) -> Device:
        store = info.data.get("store")
        if store is not None and (value == "android") != (store == "play"):
            raise PydanticCustomError(
                "device_store_mismatch", "iphone and ipad need store appStore; android needs store play"
            )
        return value


ScreenshotJobRequest = Annotated[UploadJobRequest | AppJobRequest, Field(discriminator="source")]


class CompetitorJobRequest(StrictCamelModel):
    """POST /screenshots/competitor-jobs (plan section 22.6): the top 5 apps' first screenshots for one keyword."""

    # Field order matters: the validators read store.
    store: StoreName
    country: Country = DEFAULT_COUNTRY
    language: OcrLanguage = DEFAULT_OCR_LANGUAGE
    keyword: TargetKeyword
    device: Device
    exclude_app_id: str | None = Field(default=None, min_length=1, max_length=MAX_APP_ID_CHARS)

    @field_validator("device")
    @classmethod
    def _device_matches_store(cls, value: Device, info: ValidationInfo) -> Device:
        store = info.data.get("store")
        if store is not None and (value == "android") != (store == "play"):
            raise PydanticCustomError(
                "device_store_mismatch", "iphone and ipad need store appStore; android needs store play"
            )
        return value


# --- Responses -------------------------------------------------------------------------------------------


class ScreenshotUploadResponse(CamelModel):
    upload_id: uuid.UUID
    width: int
    height: int
    bytes: int = Field(description="Size of the stored (re-encoded) image")
    content_type: Literal["image/png", "image/jpeg"]


class ScreenshotJobCreatedResponse(CamelModel):
    job_id: uuid.UUID
    status: Literal["queued"]
    total: int


class JobError(CamelModel):
    code: str
    message: str


class JobProgress(CamelModel):
    done: int
    total: int


class ScreenshotLine(CamelModel):
    text: str
    confidence: float = Field(description="0..1, 3 decimals")
    box: tuple[int, int, int, int] = Field(description="x, y, width, height in pixels of the stored image")
    role: LineRole


type CaptionScoreStatus = Literal["pass", "partial", "fail", "notChecked"]


class CaptionScoreItem(CamelModel):
    id: str
    label: str
    points: int
    max: int
    status: CaptionScoreStatus
    message: str


class CaptionScore(CamelModel):
    """Plan section 22.4: 0-100 over the items that could be checked."""

    total: int
    earned: int
    checked_max: int
    items: list[CaptionScoreItem]


class ScreenshotResult(CamelModel):
    index: int = Field(description="1-based, in store or upload order")
    status: ScreenshotStatus
    error: JobError | None = Field(default=None, exclude_if=lambda value: value is None)
    source_url: str | None
    upload_id: str | None
    width: int
    height: int
    headline: str
    subheadline: str
    caption: str
    ui_text: list[str]
    lines: list[ScreenshotLine]
    confidence: float | None = Field(description="Mean confidence of the caption lines")
    text_source: Literal["ocr", "ai"] = Field(
        default="ocr", description="ai: the caption was re-read by the AI because OCR found none or read it poorly"
    )
    caption_score: CaptionScore | None = Field(default=None, description="null for failed screenshots and old reports")


class ScreenshotStats(CamelModel):
    screenshots: int
    processed: int
    failed: int
    with_caption: int
    caption_words: int
    average_confidence: float | None = Field(description="0..1, 2 decimals")
    average_caption_score: int | None = Field(default=None, description="Mean caption score of the read screenshots")


class ScreenshotTarget(CamelModel):
    keyword: str
    count: int
    screenshots: list[int] = Field(description="1-based indexes of the screenshots whose caption holds it")
    status: Literal["found", "missing"]


class ScreenshotWarning(CamelModel):
    code: ScreenshotWarningCode
    severity: Severity
    message: str
    screenshot: int | None = Field(default=None, exclude_if=lambda value: value is None)
    keyword: str | None = Field(default=None, exclude_if=lambda value: value is None)


class ScreenshotReport(CamelModel):
    source: Literal["upload", "app"]
    app: AppSummary | None
    device: Device | None
    country: str | None
    language: str
    screenshots: list[ScreenshotResult]
    stats: ScreenshotStats
    keywords: KeywordTables = Field(description="Caption text only; per-screenshot counts keyed screenshot1..10")
    targets: list[ScreenshotTarget]
    warnings: list[ScreenshotWarning]


class CompetitorScreenshots(CamelModel):
    rank: int = Field(description="Position in the store search (your own app's position is skipped)")
    app: AppSummary
    screenshots: list[ScreenshotResult] = Field(description="The first 3 screenshots, with caption scores")


class CompetitorScreenshotReport(CamelModel):
    """Plan section 22.6: what the top apps for a keyword write on their first screenshots."""

    source: Literal["competitors"]
    keyword: str
    store: StoreName
    device: Device
    country: str
    language: str
    competitors: list[CompetitorScreenshots]
    skipped: int = Field(description="Top apps left out: no listing, or no screenshots for the device")
    keywords: KeywordTables = Field(description="Caption phrases over all apps; counts keyed app1..app5 (list order)")


type AnyScreenshotReport = Annotated[ScreenshotReport | CompetitorScreenshotReport, Field(discriminator="source")]


class ScreenshotJobResponse(CamelModel):
    job_id: uuid.UUID
    status: JobStatus
    progress: JobProgress
    result: AnyScreenshotReport | None
    error: JobError | None
    created_at: datetime
    finished_at: datetime | None


class ScreenshotLimits(CamelModel):
    max_files: int
    max_file_bytes: int
    min_side_px: int
    max_side_px: int


class ScreenshotConfigResponse(CamelModel):
    languages: list[LanguageOption]
    limits: ScreenshotLimits
    devices: dict[StoreName, list[Device]]
