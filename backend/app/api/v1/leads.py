"""POST /api/v1/leads (plan section 22.7). The email is personal data: it is stored, never logged or echoed."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.rate_limit import HOUR_SECONDS, RATE_LIMITED_RESPONSE, rate_limit
from app.db.session import get_session
from app.models import Lead
from app.schemas.leads import LeadRequest, LeadResponse

router = APIRouter(prefix="/leads", tags=["leads"])

leads_rate_limit = rate_limit("leads", lambda: get_settings().rate_limit_leads_per_hour, window_seconds=HOUR_SECONDS)


@router.post(
    "",
    summary="Save an email for an export or a full audit request",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(leads_rate_limit)],
    responses={**RATE_LIMITED_RESPONSE},
)
async def create_lead(body: LeadRequest, session: Annotated[AsyncSession, Depends(get_session)]) -> LeadResponse:
    lead = Lead(
        email=body.email,
        consent_marketing=body.consent_marketing,
        purpose=body.purpose,
        tool=body.tool,
        app_url=body.app_url,
        message=body.message.strip() if body.message and body.message.strip() else None,
        utm_json=body.utm,
    )
    lead_id = uuid.uuid4()  # set up front: the object's attributes expire at commit
    lead.id = lead_id
    session.add(lead)
    await session.commit()
    return LeadResponse(lead_id=lead_id)
