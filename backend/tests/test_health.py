"""Health probes and the error envelope."""

import asyncio
import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from app.api.v1 import health
from app.api.v1.health import ReadinessCheck, get_readiness_checks
from app.core.config import get_settings
from app.core.errors import AppError


async def _ok() -> None:
    return None


async def _fail() -> None:
    raise ConnectionError("connection refused")


def _override_checks(app: FastAPI, checks: dict[str, ReadinessCheck]) -> None:
    app.dependency_overrides[get_readiness_checks] = lambda: checks


def test_liveness(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": get_settings().app_version}


def test_readiness_all_ok(app: FastAPI, client: TestClient) -> None:
    _override_checks(app, {"database": _ok, "redis": _ok, "storage": _ok})

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "checks": {"database": "ok", "redis": "ok", "storage": "ok"}}


def test_readiness_degraded_when_one_check_fails(app: FastAPI, client: TestClient) -> None:
    _override_checks(app, {"database": _ok, "redis": _fail, "storage": _ok})

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["checks"]["database"] == "ok"
    assert body["checks"]["storage"] == "ok"
    assert body["checks"]["redis"] == "error: ConnectionError"


def test_readiness_reports_timeout(app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    async def _hang() -> None:
        await asyncio.sleep(5)

    monkeypatch.setattr(health, "CHECK_TIMEOUT_SECONDS", 0.05)
    _override_checks(app, {"database": _hang, "redis": _ok, "storage": _ok})

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert response.json()["checks"]["database"] == "error: timeout"


@pytest.mark.parametrize("header", ["X-Forwarded-Host", "X-Forwarded-For", "Forwarded"])
def test_readiness_is_hidden_from_proxied_requests(app: FastAPI, client: TestClient, header: str) -> None:
    _override_checks(app, {"database": _ok, "redis": _ok, "storage": _ok})

    response = client.get("/api/v1/health/ready", headers={header: "example.com"})

    assert response.status_code == 404
    assert response.json() == {"error": {"code": "NOT_FOUND", "message": "Not Found"}}


def test_security_headers_on_api_responses(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert "Strict-Transport-Security" not in response.headers  # production only


def test_unknown_route_returns_not_found_envelope(client: TestClient) -> None:
    response = client.get("/api/v1/does-not-exist")

    assert response.status_code == 404
    assert response.json() == {"error": {"code": "NOT_FOUND", "message": "Not Found"}}


def test_validation_error_envelope(app: FastAPI, client: TestClient) -> None:
    @app.get("/api/v1/_test/items/{item_id}")
    async def _item(item_id: int) -> dict[str, int]:
        return {"item_id": item_id}

    response = client.get("/api/v1/_test/items/not-a-number")

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR"
    assert error["message"] == "Request validation failed"
    assert error["details"][0]["loc"] == ["path", "item_id"]
    assert set(error["details"][0]) == {"loc", "msg", "type"}


def test_app_error_envelope(app: FastAPI, client: TestClient) -> None:
    @app.get("/api/v1/_test/app-error")
    async def _app_error() -> None:
        raise AppError("APP_NOT_FOUND", "App not found", status_code=404, details={"store": "ios"})

    response = client.get("/api/v1/_test/app-error")

    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "APP_NOT_FOUND", "message": "App not found", "details": {"store": "ios"}}
    }


def test_client_disconnect_is_not_a_server_error(
    app: FastAPI, client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    # A cancelled upload or a proxy cutting the body: logged as info, never as an unhandled 500.
    @app.post("/api/v1/_test/disconnect")
    async def _disconnect() -> None:
        raise ClientDisconnect

    with caplog.at_level(logging.INFO, logger="app.core.errors"):
        response = client.post("/api/v1/_test/disconnect")

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "CLIENT_DISCONNECTED"
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("Client disconnected during POST /api/v1/_test/disconnect" in r.getMessage() for r in caplog.records)


def test_unhandled_error_envelope(app: FastAPI, client: TestClient) -> None:
    @app.get("/api/v1/_test/boom")
    async def _boom() -> None:
        raise RuntimeError("secret internal detail")

    response = client.get("/api/v1/_test/boom")

    assert response.status_code == 500
    assert response.json() == {"error": {"code": "INTERNAL_ERROR", "message": "Internal server error"}}
