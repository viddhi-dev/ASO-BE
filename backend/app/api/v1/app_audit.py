"""Tool 1 app audit and competitor compare (plan section 21): store listing in, score and keyword report out."""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.api.v1.apps import STORE_UNAVAILABLE_RESPONSE, app_not_found, store_unavailable
from app.api.v1.deps import get_app_service
from app.audit.compare import compare
from app.audit.listing import listing_fields
from app.core.config import get_settings
from app.core.errors import validation_error
from app.core.rate_limit import HOUR_SECONDS, RATE_LIMITED_RESPONSE, rate_limit
from app.engine import analyze
from app.engine.stores import KEYWORD_FIELD
from app.fetchers.base import AppNotFoundError, StoreUnavailableError
from app.fetchers.links import AppInputError, parse_app_input
from app.fetchers.service import AppService
from app.schemas.app_audit import AppAuditRequest, AppAuditResponse, CompareRequest, CompareResponse
from app.schemas.keyword_density import KeywordDensityAnalyzeResponse

router = APIRouter(prefix="/keyword-density", tags=["keyword-density"])

app_audit_rate_limit = rate_limit(
    "keyword-density-app", lambda: get_settings().rate_limit_app_audit_per_hour, window_seconds=HOUR_SECONDS
)
compare_rate_limit = rate_limit(
    "keyword-density-compare", lambda: get_settings().rate_limit_compare_per_hour, window_seconds=HOUR_SECONDS
)


@router.post(
    "/app",
    summary="App audit: fetch a store listing, then score it and analyze its keywords",
    dependencies=[Depends(app_audit_rate_limit)],
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "APP_NOT_FOUND"},
        **RATE_LIMITED_RESPONSE,
        **STORE_UNAVAILABLE_RESPONSE,
    },
)
async def audit_app(
    body: AppAuditRequest,
    service: Annotated[AppService, Depends(get_app_service)],
) -> AppAuditResponse:
    try:
        ref = parse_app_input(body.input, body.store)
    except AppInputError as exc:
        raise validation_error(["body", "input"], exc.message, exc.type) from exc
    if body.keyword_field is not None and ref.store == "play":
        raise validation_error(
            ["body", "keywordField"],
            "Google Play has no keyword field; send it only for App Store apps",
            "field_not_in_store",
        )
    country = ref.country or body.country
    try:
        details = await service.details(ref, country=country, lang=body.language)
    except AppNotFoundError as exc:
        raise app_not_found(ref.store, country) from exc
    except StoreUnavailableError as exc:
        raise store_unavailable(ref.store) from exc

    subtitle_found: bool | None = None
    subtitle = None
    if details.store == "appStore":
        subtitle = await service.app_store_subtitle(details.app_id, country=details.country)
        subtitle_found = subtitle is not None
    fields = listing_fields(details, subtitle=subtitle)
    if body.keyword_field and body.keyword_field.strip():
        fields[KEYWORD_FIELD] = body.keyword_field
    result = await asyncio.to_thread(
        analyze,
        mode="fields",
        language=body.language,
        store=details.store,
        fields=fields,
        target_keywords=body.target_keywords,
        screenshot_captions=body.screenshot_captions,
    )
    return AppAuditResponse.model_validate(
        {
            "app": details,
            "fields": fields,
            "subtitle_found": subtitle_found,
            "analysis": KeywordDensityAnalyzeResponse.model_validate(result, from_attributes=True),
        },
        from_attributes=True,
    )


@router.post(
    "/compare",
    summary="Top 5 apps for one keyword: how they place it, their score, and keywords they use that you do not",
    dependencies=[Depends(compare_rate_limit)],
    responses={**RATE_LIMITED_RESPONSE, **STORE_UNAVAILABLE_RESPONSE},
)
async def compare_competitors(
    body: CompareRequest,
    service: Annotated[AppService, Depends(get_app_service)],
) -> CompareResponse:
    try:
        result = await compare(
            service,
            store=body.store,
            keyword=body.keyword,
            country=body.country,
            language=body.language,
            yours=body.fields.provided() if body.fields else None,
            exclude_app_id=body.exclude_app_id,
        )
    except StoreUnavailableError as exc:
        raise store_unavailable(body.store) from exc
    return CompareResponse.model_validate(
        {
            "keyword": body.keyword,
            "store": body.store,
            "country": body.country,
            "language": body.language,
            "competitors": result.competitors,
            "skipped": result.skipped,
            "gaps": result.gaps,
        },
        from_attributes=True,
    )
