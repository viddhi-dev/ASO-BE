"""Share links (plan section 22.7): POST /api/v1/reports and GET /api/v1/reports/{shareId}."""

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import Field

from app.fetchers.base import StoreName
from app.fetchers.countries import DEFAULT_COUNTRY
from app.schemas.app_audit import MAX_APP_ID_CHARS
from app.schemas.apps import AppSummary, Country
from app.schemas.keyword_density import CamelModel, KeywordDensityAnalyzeRequest, StrictCamelModel

type ReportTool = Literal["keyword-density", "screenshot-text"]


class SharedAudit(StrictCamelModel):
    """The audited app of a Tool 1 share: the server reads its summary again (clients never send app data)."""

    store: StoreName
    app_id: str = Field(min_length=1, max_length=MAX_APP_ID_CHARS)
    country: Country = DEFAULT_COUNTRY


class KeywordDensityShareRequest(StrictCamelModel):
    tool: Literal["keyword-density"]
    analyze: KeywordDensityAnalyzeRequest = Field(description="The analysis to share; the server runs it again")
    audit: SharedAudit | None = None


class ScreenshotShareRequest(StrictCamelModel):
    tool: Literal["screenshot-text"]
    job_id: uuid.UUID = Field(description="A finished screenshot job; its saved report is shared")


ShareRequest = Annotated[KeywordDensityShareRequest | ScreenshotShareRequest, Field(discriminator="tool")]


class ShareResponse(CamelModel):
    share_id: str
    url: str = Field(description="Site path of the shared report page")
    expires_at: datetime


class SharedReportResponse(CamelModel):
    share_id: str
    tool: ReportTool
    created_at: datetime
    expires_at: datetime
    app: AppSummary | None
    input: dict[str, Any] = Field(description="What was analyzed (Tool 1: the analyze request)")
    result: dict[str, Any] = Field(description="Tool 1: the analyze response; Tool 2: the screenshot report")
