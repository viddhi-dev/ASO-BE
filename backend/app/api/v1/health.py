"""Liveness and readiness probes."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel
from redis.asyncio import Redis

from app.core.config import get_settings
from app.db.session import ping_database
from app.storage.s3 import head_bucket

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/health", tags=["health"])

# Must stay above the S3 probe client's worst case (app/storage/s3.py), so no probe thread outlives its check.
CHECK_TIMEOUT_SECONDS = 3.0

type ReadinessCheck = Callable[[], Awaitable[None]]


class LivenessResponse(BaseModel):
    status: Literal["ok"]
    version: str


class ReadinessResponse(BaseModel):
    status: Literal["ok", "degraded"]
    checks: dict[str, str]


async def _ping_redis(redis: Redis) -> None:
    await redis.ping()


def get_readiness_checks(request: Request) -> dict[str, ReadinessCheck]:
    """Dependency that maps check name -> async probe. Tests override it to avoid real services."""
    state = request.app.state
    return {
        "database": partial(ping_database, state.engine),
        "redis": partial(_ping_redis, state.redis),
        "storage": partial(head_bucket, state.s3_probe, get_settings().s3_bucket),
    }


async def _run_check(name: str, check: ReadinessCheck) -> str:
    try:
        await asyncio.wait_for(check(), timeout=CHECK_TIMEOUT_SECONDS)
    except TimeoutError:
        logger.warning("Readiness check %r timed out after %.1fs", name, CHECK_TIMEOUT_SECONDS)
        return "error: timeout"
    except Exception as exc:
        # Detail goes to logs only (no traceback: probes repeat every few seconds while a service is down).
        # The response carries just the exception type so it never leaks hostnames or credentials.
        logger.warning("Readiness check %r failed: %s: %s", name, type(exc).__name__, exc)
        return f"error: {type(exc).__name__}"
    return "ok"


# Headers a reverse proxy adds; the Next.js /api rewrite always sets X-Forwarded-Host.
_PROXY_HEADERS = ("x-forwarded-host", "x-forwarded-for", "forwarded")


def internal_only(request: Request) -> None:
    """404 for requests that came through a reverse proxy, i.e. from the public site.

    Checked here rather than only in the proxy's path rules: the API sees the decoded path, so URL-encoding
    tricks (/api/v1/health/%72eady) cannot slip past it.
    """
    if any(name in request.headers for name in _PROXY_HEADERS):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)


@router.get("", summary="Liveness probe (no external calls)")
async def liveness() -> LivenessResponse:
    return LivenessResponse(status="ok", version=get_settings().app_version)


@router.get(
    "/ready",
    summary="Readiness probe (database, redis, storage); internal network only",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ReadinessResponse}},
    # Fans out to every dependency and names internal services: never served to proxied (public) requests.
    dependencies=[Depends(internal_only)],
)
async def readiness(
    response: Response,
    checks: Annotated[dict[str, ReadinessCheck], Depends(get_readiness_checks)],
) -> ReadinessResponse:
    names = list(checks)
    results = await asyncio.gather(*(_run_check(name, checks[name]) for name in names))
    outcome = dict(zip(names, results, strict=True))
    healthy = all(result == "ok" for result in results)
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(status="ok" if healthy else "degraded", checks=outcome)
