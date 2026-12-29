"""Shared fixtures. Tests never touch real Postgres, Redis or MinIO."""

import os

# Forced (not setdefault) so tests stay hermetic even inside the compose api container, whose env points at
# real services. Must run before any `app` import. Values are placeholders and are never contacted.
os.environ.update(
    {
        "APP_ENV": "test",
        "DATABASE_URL": "postgresql+asyncpg://test:test@localhost:5432/test",
        "REDIS_URL": "redis://redis-test:6390/3",  # non-default host/port/db so wiring tests can tell it was read
        "S3_ENDPOINT_URL": "http://localhost:9000",
        "S3_ACCESS_KEY": "test",
        "S3_SECRET_KEY": "test",
        "CORS_ORIGINS": "http://localhost:3100",
        # The worker container defaults to the real engine; tests use the deterministic one unless they ask.
        "OCR_ENGINE": "fake",
        # A key in .env would switch AI on, and the tests would send their texts to Google.
        "AI_PROVIDER": "gemini",
        "GEMINI_API_KEY": "",
    }
)

from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.api.v1.deps import get_app_service, get_job_queue, get_object_storage
from app.core.rate_limit import FixedWindowRateLimiter, get_rate_limiter
from app.db.base import Base
from app.db.session import get_session
from app.fetchers.cache import JsonCache
from app.fetchers.service import AppService
from app.main import create_app
from app.models import Job  # noqa: F401 -- importing app.models registers every table on Base.metadata
from tests.fakes import FAKE_NOW, FakeJobQueue, FakeKeyValueRedis, FakeRedis, MemoryStorage
from tests.store_fixtures import FakeAppStore, FakePlay, FakeSubtitles


@pytest.fixture
def fake_redis() -> FakeRedis:
    return FakeRedis()


@pytest.fixture
def app(fake_redis: FakeRedis) -> FastAPI:
    application = create_app()
    # Rate-limited routes never reach real Redis in tests; individual tests override this again as needed.
    application.dependency_overrides[get_rate_limiter] = lambda: FixedWindowRateLimiter(
        fake_redis,  # type: ignore[arg-type]  # duck-typed stand-in for redis.asyncio.Redis
        clock=lambda: FAKE_NOW,
    )
    return application


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    # Entering the context runs the lifespan; all clients connect lazily, so no service is needed.
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


# --- Tool 2: database, storage, queue and store fakes ------------------------------------------------------


@pytest.fixture
def db_sessionmaker(tmp_path: Path) -> async_sessionmaker[AsyncSession]:
    """The real models on a fresh SQLite file. NullPool: every session opens its own connection, so the
    sessionmaker works on any event loop (pytest-asyncio's and the TestClient's)."""
    path = tmp_path / "test.db"
    sync_engine = create_engine(f"sqlite:///{path}")
    Base.metadata.create_all(sync_engine)
    sync_engine.dispose()
    engine = create_async_engine(f"sqlite+aiosqlite:///{path}", poolclass=NullPool)
    return async_sessionmaker(engine, expire_on_commit=False)


@pytest.fixture
def memory_storage() -> MemoryStorage:
    return MemoryStorage()


@pytest.fixture
def job_queue() -> FakeJobQueue:
    return FakeJobQueue()


@pytest.fixture
def cache_redis() -> FakeKeyValueRedis:
    return FakeKeyValueRedis()


@pytest.fixture
def fake_app_store() -> FakeAppStore:
    return FakeAppStore()


@pytest.fixture
def fake_play() -> FakePlay:
    return FakePlay()


@pytest.fixture
def fake_subtitles() -> FakeSubtitles:
    return FakeSubtitles()


@pytest.fixture
def tool_app(
    app: FastAPI,
    db_sessionmaker: async_sessionmaker[AsyncSession],
    memory_storage: MemoryStorage,
    job_queue: FakeJobQueue,
    cache_redis: FakeKeyValueRedis,
    fake_app_store: FakeAppStore,
    fake_play: FakePlay,
    fake_subtitles: FakeSubtitles,
) -> FastAPI:
    async def session_override() -> AsyncIterator[AsyncSession]:
        async with db_sessionmaker() as session:
            yield session

    service = AppService(
        fake_app_store,
        fake_play,
        JsonCache(cache_redis),  # type: ignore[arg-type]  # fake Redis
        subtitles=fake_subtitles,
    )
    app.dependency_overrides[get_session] = session_override
    app.dependency_overrides[get_object_storage] = lambda: memory_storage
    app.dependency_overrides[get_job_queue] = lambda: job_queue
    app.dependency_overrides[get_app_service] = lambda: service
    return app


@pytest.fixture
def tool_client(tool_app: FastAPI) -> Iterator[TestClient]:
    with TestClient(tool_app, raise_server_exceptions=False) as test_client:
        yield test_client
