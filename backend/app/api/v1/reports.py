"""Share links (plan section 22.7). Clients never send a result: Tool 1 shares are analyzed again on the server,
Tool 2 shares copy a finished job's saved report. Shared reports last SHARED_REPORT_DAYS."""

import asyncio
import re
import secrets
from datetime import timedelta
from typing import Annotated

from fastapi import APIRouter, Body, Depends, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.apps import STORE_UNAVAILABLE_RESPONSE, app_not_found, store_unavailable
from app.api.v1.deps import get_app_service
from app.core.config import get_settings
from app.core.errors import AppError
from app.core.rate_limit import HOUR_SECONDS, RATE_LIMITED_RESPONSE, rate_limit
from app.db.session import get_session
from app.engine import analyze
from app.fetchers.base import AppNotFoundError, StoreUnavailableError
from app.fetchers.links import AppReference
from app.fetchers.service import AppService
from app.models import Job, Report
from app.models.types import as_utc, utc_now
from app.schemas.apps import AppSummary
from app.schemas.keyword_density import KeywordDensityAnalyzeResponse
from app.schemas.reports import (
    KeywordDensityShareRequest,
    ScreenshotShareRequest,
    SharedReportResponse,
    ShareRequest,
    ShareResponse,
)
from app.screenshots.repository import SHARED_REPORT_DAYS, retention_cutoff, shared_retention_cutoff

router = APIRouter(prefix="/reports", tags=["reports"])

shares_rate_limit = rate_limit("shares", lambda: get_settings().rate_limit_shares_per_hour, window_seconds=HOUR_SECONDS)

SHARE_ID_BYTES = 9  # 12 URL-safe characters
SHARE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{12}$")
SHARE_PATH = "/tools/r/"
REPORT_TOOL_KEYWORD_DENSITY = "keyword-density"
REPORT_TOOL_SCREENSHOTS = "screenshot-text"

Session = Annotated[AsyncSession, Depends(get_session)]


def _not_found() -> AppError:
    return AppError(
        "REPORT_NOT_FOUND",
        "This shared report does not exist or has expired.",
        status_code=status.HTTP_404_NOT_FOUND,
    )


async def _keyword_density_report(body: KeywordDensityShareRequest, service: AppService) -> Report:
    request = body.analyze
    app: AppSummary | None = None
    if body.audit is not None:
        audit = body.audit
        ref = AppReference(audit.store, "id" if audit.store == "appStore" else "package", audit.app_id)
        try:
            details = await service.details(ref, country=audit.country, lang=request.language)
        except AppNotFoundError as exc:
            raise app_not_found(audit.store, audit.country) from exc
        except StoreUnavailableError as exc:
            raise store_unavailable(audit.store) from exc
        app = AppSummary.model_validate(details.summary(), from_attributes=True)
    result = await asyncio.to_thread(
        analyze,
        mode=request.mode,
        language=request.language,
        store=request.store,
        fields=request.fields.provided() if request.fields else None,
        text=request.text,
        target_keywords=request.target_keywords,
        remove_stop_words=request.options.remove_stop_words,
        min_count=request.options.min_count,
        screenshot_captions=request.screenshot_captions,
    )
    response = KeywordDensityAnalyzeResponse.model_validate(result, from_attributes=True)
    return Report(
        tool=REPORT_TOOL_KEYWORD_DENSITY,
        store=request.store,
        country=body.audit.country if body.audit else None,
        input_json={
            "analyze": request.model_dump(mode="json", by_alias=True, exclude_none=True),
            "app": app.model_dump(mode="json", by_alias=True) if app else None,
        },
        result_json=response.model_dump(mode="json", by_alias=True),
        score=response.score.total if response.score else None,
        score_version=response.score.version if response.score else None,
    )


async def _screenshot_report(body: ScreenshotShareRequest, session: AsyncSession) -> Report:
    job = await session.get(Job, body.job_id)
    if job is None or job.report_id is None or job.status != "done" or as_utc(job.created_at) < retention_cutoff():
        raise AppError(
            "JOB_NOT_FOUND",
            "Only a finished screenshot job from the last 7 days can be shared.",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    saved = await session.get(Report, job.report_id)
    if saved is None:
        raise _not_found()
    app = saved.result_json.get("app") if isinstance(saved.result_json, dict) else None
    return Report(
        tool=REPORT_TOOL_SCREENSHOTS,
        store=saved.store,
        country=saved.country,
        input_json={"jobId": str(job.id), "app": app},
        result_json=saved.result_json,
    )


@router.post(
    "",
    summary="Create a share link for a result (the server rebuilds or copies the result)",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(shares_rate_limit)],
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "JOB_NOT_FOUND or APP_NOT_FOUND"},
        **RATE_LIMITED_RESPONSE,
        **STORE_UNAVAILABLE_RESPONSE,
    },
)
async def create_share(
    body: Annotated[ShareRequest, Body()],
    session: Session,
    service: Annotated[AppService, Depends(get_app_service)],
) -> ShareResponse:
    if isinstance(body, KeywordDensityShareRequest):
        report = await _keyword_density_report(body, service)
    else:
        report = await _screenshot_report(body, session)
    # Values are kept in locals: after the commit the ORM object's attributes expire (no lazy loads under asyncio).
    share_id = secrets.token_urlsafe(SHARE_ID_BYTES)
    created = utc_now()
    report.share_id = share_id
    report.created_at = created
    session.add(report)
    await session.commit()
    return ShareResponse(
        share_id=share_id,
        url=f"{SHARE_PATH}{share_id}",
        expires_at=created + timedelta(days=SHARED_REPORT_DAYS),
    )


@router.get(
    "/{share_id}",
    summary="A shared report",
    responses={status.HTTP_404_NOT_FOUND: {"description": "REPORT_NOT_FOUND: unknown or expired"}},
)
async def get_share(share_id: str, session: Session) -> SharedReportResponse:
    if not SHARE_ID_PATTERN.match(share_id):
        raise _not_found()
    report = (await session.execute(select(Report).where(Report.share_id == share_id))).scalar_one_or_none()
    if report is None or as_utc(report.created_at) < shared_retention_cutoff():
        raise _not_found()
    created = as_utc(report.created_at)
    app = report.input_json.get("app") if isinstance(report.input_json, dict) else None
    return SharedReportResponse(
        share_id=share_id,
        tool=report.tool,  # type: ignore[arg-type]  # only the two tools create shared reports
        created_at=created,
        expires_at=created + timedelta(days=SHARED_REPORT_DAYS),
        app=AppSummary.model_validate(app) if app else None,
        input={key: value for key, value in report.input_json.items() if key != "app"},
        result=report.result_json,
    )
