"""Aggregates every v1 router under the /api/v1 prefix."""

from fastapi import APIRouter

from app.api.v1 import ai, app_audit, apps, health, keyword_density, leads, reports, screenshots

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(keyword_density.router)
api_router.include_router(app_audit.router)
api_router.include_router(apps.router)
api_router.include_router(screenshots.router)
api_router.include_router(ai.router)
api_router.include_router(leads.router)
api_router.include_router(reports.router)
