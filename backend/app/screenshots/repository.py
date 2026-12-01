"""Database access for Tool 2: stored screenshots, OCR jobs and their reports. Every function commits."""

import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import and_, delete, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Job, Report, Screenshot
from app.models.types import utc_now

# Files, rows and results expire after this many days (decision 18).
RETENTION_DAYS = 7
SHARED_REPORT_DAYS = 30  # share links (plan section 22.7)
JOB_TYPE_SCREENSHOTS = "screenshots"
JOB_TYPE_COMPETITOR_SCREENSHOTS = "competitor_screenshots"
REPORT_TOOL_SCREENSHOTS = "screenshot-text"


def retention_cutoff(now: datetime | None = None) -> datetime:
    return (now or utc_now()) - timedelta(days=RETENTION_DAYS)


async def add_screenshot(
    session: AsyncSession,
    *,
    screenshot_id: uuid.UUID,
    source: str,
    storage_key: str,
    content_type: str,
    width: int,
    height: int,
    size_bytes: int,
    source_url: str | None = None,
) -> Screenshot:
    row = Screenshot(
        id=screenshot_id,
        source=source,
        storage_key=storage_key,
        source_url=source_url,
        content_type=content_type,
        width=width,
        height=height,
        bytes=size_bytes,
    )
    session.add(row)
    await session.commit()
    return row


async def find_uploads(
    session: AsyncSession, upload_ids: Sequence[uuid.UUID], *, since: datetime
) -> dict[uuid.UUID, Screenshot]:
    """Uploads among `upload_ids` that still exist (stored at or after `since`)."""
    if not upload_ids:
        return {}
    rows = await session.scalars(
        select(Screenshot).where(
            Screenshot.id.in_(upload_ids), Screenshot.source == "upload", Screenshot.created_at >= since
        )
    )
    return {row.id: row for row in rows}


async def create_job(
    session: AsyncSession, *, input_json: dict[str, Any], total: int, job_type: str = JOB_TYPE_SCREENSHOTS
) -> Job:
    job = Job(type=job_type, status="queued", progress_done=0, progress_total=total, input_json=input_json)
    session.add(job)
    await session.commit()
    return job


async def get_job(session: AsyncSession, job_id: uuid.UUID) -> Job | None:
    return await session.get(Job, job_id)


async def get_report(session: AsyncSession, report_id: uuid.UUID) -> Report | None:
    return await session.get(Report, report_id)


async def mark_running(session: AsyncSession, job_id: uuid.UUID) -> Job | None:
    """Start (or, after a worker restart, restart) a job that is not finished; None if it is gone or finished."""
    job = await session.get(Job, job_id)
    if job is None or job.status in {"done", "failed"}:
        return None
    job.status = "running"
    job.progress_done = 0
    job.started_at = utc_now()
    await session.commit()
    return job


async def set_progress(session: AsyncSession, job_id: uuid.UUID, done: int) -> None:
    await session.execute(update(Job).where(Job.id == job_id).values(progress_done=done))
    await session.commit()


async def finish_job(
    session: AsyncSession,
    job_id: uuid.UUID,
    *,
    result_json: dict[str, Any],
    input_json: dict[str, Any],
    store: str | None,
    country: str | None,
) -> Report:
    report = Report(
        tool=REPORT_TOOL_SCREENSHOTS, store=store, country=country, input_json=input_json, result_json=result_json
    )
    session.add(report)
    await session.flush()
    await session.execute(
        update(Job)
        .where(Job.id == job_id)
        .values(status="done", progress_done=Job.progress_total, report_id=report.id, finished_at=utc_now())
    )
    await session.commit()
    return report


async def fail_job(session: AsyncSession, job_id: uuid.UUID, *, code: str, message: str) -> None:
    await session.execute(
        update(Job)
        .where(Job.id == job_id)
        .values(status="failed", error_code=code, error_message=message, finished_at=utc_now())
    )
    await session.commit()


async def delete_expired(
    session: AsyncSession, cutoff: datetime, *, shared_cutoff: datetime | None = None
) -> dict[str, int]:
    """Delete rows created before `cutoff`; shared reports (with a share_id) only before `shared_cutoff` (plan
    section 22.7: share links last 30 days). Jobs go first: they point at reports."""
    shared_cutoff = shared_cutoff or cutoff
    counts: dict[str, int] = {}
    statements = (
        ("jobs", delete(Job).where(Job.created_at < cutoff)),
        (
            "reports",
            delete(Report).where(
                or_(
                    and_(Report.share_id.is_(None), Report.created_at < cutoff),
                    and_(Report.share_id.is_not(None), Report.created_at < shared_cutoff),
                )
            ),
        ),
        ("screenshots", delete(Screenshot).where(Screenshot.created_at < cutoff)),
    )
    for name, statement in statements:
        result = await session.execute(statement)
        counts[name] = int(getattr(result, "rowcount", 0) or 0)
    await session.commit()
    return counts


def shared_retention_cutoff(now: datetime | None = None) -> datetime:
    """Shared reports older than this are gone (share links last SHARED_REPORT_DAYS)."""
    return (now or utc_now()) - timedelta(days=SHARED_REPORT_DAYS)
