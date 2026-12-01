"""Store app endpoints: search by name, and resolve a pasted link or ID to the app and its screenshot URLs."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, status

from app.api.v1.deps import get_app_service
from app.core.config import get_settings
from app.core.errors import AppError, validation_error
from app.core.rate_limit import RATE_LIMITED_RESPONSE, rate_limit
from app.fetchers.base import STORE_LABELS, AppNotFoundError, StoreName, StoreUnavailableError
from app.fetchers.links import AppInputError, parse_app_input
from app.fetchers.service import AppService
from app.schemas.apps import AppDetails, AppResolveRequest, AppSearchQuery, AppSearchResponse, AppSummary

router = APIRouter(prefix="/apps", tags=["apps"])

search_rate_limit = rate_limit("apps-search", lambda: get_settings().rate_limit_apps_search_per_min)
resolve_rate_limit = rate_limit("apps-resolve", lambda: get_settings().rate_limit_apps_resolve_per_min)

STORE_UNAVAILABLE_RESPONSE = {
    status.HTTP_502_BAD_GATEWAY: {"description": "STORE_UNAVAILABLE: the store did not answer; upload instead"}
}


def store_unavailable(store: StoreName) -> AppError:
    return AppError(
        "STORE_UNAVAILABLE",
        f"{STORE_LABELS[store]} is not responding right now. Try again in a minute, or upload the screenshots instead.",
        status_code=status.HTTP_502_BAD_GATEWAY,
    )


def app_not_found(store: StoreName, country: str) -> AppError:
    return AppError(
        "APP_NOT_FOUND",
        f"No such app in the {STORE_LABELS[store]} for country {country.upper()}.",
        status_code=status.HTTP_404_NOT_FOUND,
    )


@router.get(
    "/search",
    summary="Find apps by name in one store and country",
    dependencies=[Depends(search_rate_limit)],
    responses={**RATE_LIMITED_RESPONSE, **STORE_UNAVAILABLE_RESPONSE},
)
async def search_apps(
    query: Annotated[AppSearchQuery, Query()],
    service: Annotated[AppService, Depends(get_app_service)],
) -> AppSearchResponse:
    try:
        apps = await service.search(query.store, query.q, country=query.country, lang=query.lang, limit=query.limit)
    except AppNotFoundError:
        apps = []
    except StoreUnavailableError as exc:
        raise store_unavailable(query.store) from exc
    return AppSearchResponse(results=[AppSummary.model_validate(app, from_attributes=True) for app in apps])


@router.post(
    "/resolve",
    summary="App metadata and screenshot URLs for a store link, App Store ID, bundle ID or package name",
    dependencies=[Depends(resolve_rate_limit)],
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "APP_NOT_FOUND"},
        **RATE_LIMITED_RESPONSE,
        **STORE_UNAVAILABLE_RESPONSE,
    },
)
async def resolve_app(
    body: AppResolveRequest,
    service: Annotated[AppService, Depends(get_app_service)],
) -> AppDetails:
    try:
        ref = parse_app_input(body.input, body.store)
    except AppInputError as exc:
        raise validation_error(["body", "input"], exc.message, exc.type) from exc
    country = ref.country or body.country  # a country in the link wins; the response echoes the one used
    try:
        details = await service.details(ref, country=country, lang=body.lang)
    except AppNotFoundError as exc:
        raise app_not_found(ref.store, country) from exc
    except StoreUnavailableError as exc:
        raise store_unavailable(ref.store) from exc
    return AppDetails.model_validate(details, from_attributes=True)
