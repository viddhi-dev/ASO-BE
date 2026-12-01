"""FastAPI application factory. Run with: uvicorn app.main:app"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from arq.connections import ArqRedis
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from redis.asyncio import Redis

from app.ai.service import AIService, create_ai_provider
from app.api.v1.router import api_router
from app.core.body_limit import BodySizeLimitMiddleware
from app.core.config import get_settings
from app.core.errors import register_error_handlers
from app.core.logging import configure_logging
from app.core.security_headers import SecurityHeadersMiddleware
from app.db.session import create_engine, create_sessionmaker
from app.engine.warmup import warm_up_engine
from app.fetchers.app_store import ItunesAppStoreFetcher, create_itunes_client
from app.fetchers.app_store_page import AppStorePageSubtitles, create_app_store_page_client
from app.fetchers.cache import JsonCache
from app.fetchers.play_store import ScraperPlayStoreFetcher
from app.fetchers.service import AppService
from app.storage.objects import S3ObjectStorage
from app.storage.s3 import create_s3_client, create_s3_probe_client
from app.workers.queue import ArqJobQueue


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create shared clients once per process. All connect lazily, so startup never waits on a service."""
    settings = get_settings()
    # Language data is local files: load it all before serving, so no request pays for it.
    await asyncio.to_thread(warm_up_engine)
    engine = create_engine(settings)
    redis = Redis.from_url(settings.redis_url)
    app.state.engine = engine
    app.state.sessionmaker = create_sessionmaker(engine)
    app.state.redis = redis
    app.state.s3 = create_s3_client(settings)
    app.state.s3_probe = create_s3_probe_client(settings)
    app.state.storage = S3ObjectStorage(app.state.s3, settings.s3_bucket)
    itunes = create_itunes_client()
    app_store_pages = create_app_store_page_client()
    app.state.app_service = AppService(
        ItunesAppStoreFetcher(itunes),
        ScraperPlayStoreFetcher(),
        JsonCache(redis),
        subtitles=AppStorePageSubtitles(app_store_pages),
    )
    # arq's client shares the Redis connection pool (closed with `redis` below).
    app.state.job_queue = ArqJobQueue(ArqRedis(pool_or_conn=redis.connection_pool))
    app.state.ai_service = AIService(
        create_ai_provider(settings), redis, max_calls_per_day=settings.ai_max_calls_per_day
    )
    try:
        yield
    finally:
        await app.state.ai_service.aclose()
        await itunes.aclose()
        await app_store_pages.aclose()
        await redis.aclose()
        await engine.dispose()


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    # Docs live under /api so the Next.js "/api/:path*" rewrite exposes them in development.
    docs_enabled = not settings.is_production
    app = FastAPI(
        title="ASO Toolkit API",
        version=settings.app_version,
        lifespan=lifespan,
        docs_url="/api/docs" if docs_enabled else None,
        swagger_ui_oauth2_redirect_url="/api/docs/oauth2-redirect" if docs_enabled else None,
        redoc_url=None,
        openapi_url="/api/openapi.json" if docs_enabled else None,
    )

    # The last middleware added runs first: security headers wrap CORS, which wraps the body size cap, so a
    # 413 still gets both sets of headers.
    app.add_middleware(BodySizeLimitMiddleware)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["*"],
        )
    app.add_middleware(SecurityHeadersMiddleware, hsts=settings.is_production)

    register_error_handlers(app)
    app.include_router(api_router)
    return app


app = create_app()
