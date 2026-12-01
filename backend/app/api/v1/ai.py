"""AI endpoints (plan sections 22.1 and 22.2): which AI features are on, and the AI field rewrite."""

from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.ai.base import AIError, AIQuotaError
from app.ai.rewrite import brief_for, rewrite_field
from app.ai.service import AIService
from app.api.v1.deps import get_ai_service
from app.core.config import get_settings
from app.core.errors import AppError
from app.core.rate_limit import HOUR_SECONDS, RATE_LIMITED_RESPONSE, rate_limit
from app.schemas.ai import AiStatusResponse, RewriteRequest, RewriteResponse
from app.schemas.keyword_density import DensityWarning, TargetKeywordStat

router = APIRouter(prefix="/ai", tags=["ai"])

ai_rewrite_rate_limit = rate_limit(
    "ai-rewrite", lambda: get_settings().rate_limit_ai_per_hour, window_seconds=HOUR_SECONDS
)

AI_ERROR_RESPONSES = {
    status.HTTP_502_BAD_GATEWAY: {"description": "AI_UNAVAILABLE: the AI provider did not give a usable answer"},
    status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "AI_DISABLED or AI_QUOTA_REACHED"},
}


def ai_disabled() -> AppError:
    return AppError(
        "AI_DISABLED", "AI features are not switched on for this site.", status_code=status.HTTP_503_SERVICE_UNAVAILABLE
    )


def ai_error(exc: AIError) -> AppError:
    if isinstance(exc, AIQuotaError):
        return AppError(
            "AI_QUOTA_REACHED",
            "The free AI budget for today is used up. Please try again tomorrow.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    return AppError(
        "AI_UNAVAILABLE",
        "The AI could not write a version right now. Please try again in a minute.",
        status_code=status.HTTP_502_BAD_GATEWAY,
    )


@router.get("/status", summary="Which AI features are switched on")
async def ai_status(service: Annotated[AIService, Depends(get_ai_service)]) -> AiStatusResponse:
    enabled = service.enabled
    return AiStatusResponse(rewrite=enabled, vision_fallback=enabled and get_settings().ai_vision_max_per_job > 0)


@router.post(
    "/rewrite",
    summary="Rewrite one listing field with the target keywords, within the store limit",
    responses={**RATE_LIMITED_RESPONSE, **AI_ERROR_RESPONSES},
)
async def rewrite(
    body: RewriteRequest,
    service: Annotated[AIService, Depends(get_ai_service)],
    _: Annotated[None, Depends(ai_rewrite_rate_limit)],
) -> RewriteResponse:
    if not service.enabled:
        raise ai_disabled()
    listing = body.context.provided() if body.context else {}
    listing = {**listing, body.field: body.text}
    brief = brief_for(
        store=body.store,
        language=body.language,
        field=body.field,
        text=body.text,
        targets=body.target_keywords,
        listing=listing,
    )
    try:
        outcome = await rewrite_field(service, brief, listing)
    except AIError as exc:
        raise ai_error(exc) from exc
    return RewriteResponse(
        field=body.field,
        text=outcome.text,
        length=len(outcome.text),
        limit=brief.limit,
        targets=[TargetKeywordStat.model_validate(t, from_attributes=True) for t in outcome.listing.targets],
        warnings=[DensityWarning.model_validate(w, from_attributes=True) for w in outcome.warnings],
    )
