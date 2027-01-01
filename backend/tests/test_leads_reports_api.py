"""POST /api/v1/leads and share links (POST /api/v1/reports, GET /api/v1/reports/{shareId}), plan section 22.7."""

import uuid
from datetime import timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models import Job, Lead, Report
from app.models.types import utc_now
from app.screenshots.repository import create_job, delete_expired, finish_job, retention_cutoff
from tests.store_fixtures import CALM_ID

LEADS = "/api/v1/leads"
REPORTS = "/api/v1/reports"
LEAD = {"email": " Dev@Example.COM ", "purpose": "export_csv", "tool": "keyword-density"}
ANALYZE = {"mode": "fields", "store": "appStore", "fields": {"title": "Calm: Sleep"}, "targetKeywords": ["sleep"]}


async def _all(sessionmaker: async_sessionmaker[AsyncSession], model: Any) -> list[Any]:
    async with sessionmaker() as session:
        return list((await session.execute(select(model))).scalars())


# --- leads ---------------------------------------------------------------------------------------------------


async def test_lead_is_saved_with_a_normalized_email(
    tool_client: TestClient, db_sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    body = {**LEAD, "consentMarketing": True, "appUrl": "https://apps.apple.com/us/app/id1", "utm": {"source": "x"}}
    response = tool_client.post(LEADS, json=body)

    assert response.status_code == 201, response.text
    [lead] = await _all(db_sessionmaker, Lead)
    assert str(lead.id) == response.json()["leadId"]
    assert (lead.email, lead.consent_marketing, lead.purpose, lead.utm_json) == (
        "dev@example.com",
        True,
        "export_csv",
        {"source": "x"},
    )
    assert "example" not in response.text  # the email is never echoed


@pytest.mark.parametrize(
    "source",
    [
        "screenshot-text",
        "screenshot-resizer",
        "screenshot-compressor",
        "device-frames",
        "backgrounds",
        "localization",
        "sequence",
        "website",
    ],
)
async def test_an_audit_can_be_asked_for_on_every_page(
    tool_client: TestClient, db_sessionmaker: async_sessionmaker[AsyncSession], source: str
) -> None:
    body = {**LEAD, "purpose": "expert_audit", "tool": source, "message": "Which keyword is best?"}
    assert tool_client.post(LEADS, json=body).status_code == 201
    [lead] = await _all(db_sessionmaker, Lead)
    assert (lead.tool, lead.purpose, lead.message) == (source, "expert_audit", "Which keyword is best?")


@pytest.mark.parametrize(
    ("change", "error_type"),
    [
        ({"tool": "home"}, "literal_error"),
        ({"email": "not-an-email"}, "email_invalid"),
        ({"email": "a@b"}, "email_invalid"),
        ({"email": "<x>@evil.com"}, "email_invalid"),
        ({"purpose": "newsletter"}, "literal_error"),
        ({"appUrl": "javascript:alert(1)"}, "url_invalid"),
        ({"message": "x" * 2001}, "string_too_long"),
    ],
)
def test_invalid_leads_are_422(tool_client: TestClient, change: dict[str, Any], error_type: str) -> None:
    response = tool_client.post(LEADS, json={**LEAD, **change})
    assert response.status_code == 422
    assert error_type in {d["type"] for d in response.json()["error"]["details"]}


# --- share links: Tool 1 -------------------------------------------------------------------------------------


def test_keyword_density_share_is_analyzed_again_and_read_back(tool_client: TestClient) -> None:
    response = tool_client.post(REPORTS, json={"tool": "keyword-density", "analyze": ANALYZE})

    assert response.status_code == 201, response.text
    created = response.json()
    assert len(created["shareId"]) == 12
    assert created["url"] == f"/tools/r/{created['shareId']}"

    shared = tool_client.get(f"{REPORTS}/{created['shareId']}").json()
    assert shared["tool"] == "keyword-density"
    assert shared["app"] is None
    assert shared["input"]["analyze"]["fields"] == {"title": "Calm: Sleep"}
    assert shared["result"]["targets"][0]["keyword"] == "sleep"
    assert shared["result"]["score"]["version"] == "2"
    assert shared["expiresAt"] == created["expiresAt"]


def test_audit_share_reads_the_app_from_the_store(tool_client: TestClient) -> None:
    body = {"tool": "keyword-density", "analyze": ANALYZE, "audit": {"store": "appStore", "appId": CALM_ID}}
    share_id = tool_client.post(REPORTS, json=body).json()["shareId"]

    shared = tool_client.get(f"{REPORTS}/{share_id}").json()
    assert shared["app"]["appId"] == CALM_ID
    assert shared["app"]["title"]


def test_clients_cannot_send_a_result(tool_client: TestClient) -> None:
    response = tool_client.post(REPORTS, json={"tool": "keyword-density", "analyze": ANALYZE, "result": {"x": 1}})
    assert response.status_code == 422


@pytest.mark.parametrize("share_id", ["short", "x" * 12 + "/", "aaaaaaaaaaaa"])
def test_unknown_share_ids_are_404(tool_client: TestClient, share_id: str) -> None:
    response = tool_client.get(f"{REPORTS}/{share_id}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] in {"REPORT_NOT_FOUND", "NOT_FOUND"}


# --- share links: Tool 2 and retention -----------------------------------------------------------------------


async def _done_job(sessionmaker: async_sessionmaker[AsyncSession]) -> uuid.UUID:
    async with sessionmaker() as session:
        job = await create_job(session, input_json={"source": "upload"}, total=1)
        job_id = job.id
        await finish_job(
            session, job_id, result_json={"source": "upload", "app": None}, input_json={}, store=None, country=None
        )
    return job_id


async def test_screenshot_share_copies_the_saved_report(
    tool_client: TestClient, db_sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    job_id = await _done_job(db_sessionmaker)

    response = tool_client.post(REPORTS, json={"tool": "screenshot-text", "jobId": str(job_id)})

    assert response.status_code == 201, response.text
    shared = tool_client.get(f"{REPORTS}/{response.json()['shareId']}").json()
    assert shared["tool"] == "screenshot-text"
    assert shared["result"] == {"source": "upload", "app": None}
    assert shared["input"] == {"jobId": str(job_id)}


def test_unknown_or_unfinished_jobs_cannot_be_shared(tool_client: TestClient) -> None:
    response = tool_client.post(REPORTS, json={"tool": "screenshot-text", "jobId": str(uuid.uuid4())})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "JOB_NOT_FOUND"


async def test_shared_reports_outlive_the_7_day_cleanup_until_30_days(
    tool_client: TestClient, db_sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    share_id = tool_client.post(REPORTS, json={"tool": "keyword-density", "analyze": ANALYZE}).json()["shareId"]

    async with db_sessionmaker() as session:
        await session.execute(update(Report).values(created_at=utc_now() - timedelta(days=10)))
        await session.commit()
        await delete_expired(session, retention_cutoff(), shared_cutoff=utc_now() - timedelta(days=30))
    assert tool_client.get(f"{REPORTS}/{share_id}").status_code == 200

    async with db_sessionmaker() as session:
        await session.execute(update(Report).values(created_at=utc_now() - timedelta(days=31)))
        await session.commit()
    assert tool_client.get(f"{REPORTS}/{share_id}").status_code == 404  # expired even before the cleanup runs
    async with db_sessionmaker() as session:
        await delete_expired(session, retention_cutoff(), shared_cutoff=utc_now() - timedelta(days=30))
    assert await _all(db_sessionmaker, Report) == []
    assert await _all(db_sessionmaker, Job) == []
