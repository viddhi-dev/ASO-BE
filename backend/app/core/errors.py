"""Error types and handlers. Every error response uses one envelope:

    {"error": {"code": "UPPER_SNAKE", "message": "human text", "details": ...optional}}

The frontend's `ApiErrorBody` type in lib/api.ts reads this shape.
"""

import logging
from http import HTTPStatus
from typing import Any, cast

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect

logger = logging.getLogger(__name__)

# Codes that differ from the HTTPStatus enum name; everything else falls back to HTTPStatus(...).name.
_STATUS_CODES: dict[int, str] = {
    status.HTTP_422_UNPROCESSABLE_CONTENT: "VALIDATION_ERROR",
    status.HTTP_429_TOO_MANY_REQUESTS: "RATE_LIMITED",
    status.HTTP_500_INTERNAL_SERVER_ERROR: "INTERNAL_ERROR",
}


class AppError(Exception):
    """Raise from application code to return a typed error envelope."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        details: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details
        self.headers = headers


def validation_error(loc: list[str | int], message: str, type_: str) -> AppError:
    """A 422 VALIDATION_ERROR raised by route code, in the same shape as a request validation failure, so
    clients read `details[].type` the same way whichever layer found the problem."""
    return AppError(
        "VALIDATION_ERROR",
        "Request validation failed",
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        details=[{"loc": loc, "msg": message, "type": type_}],
    )


def error_response(
    status_code: int,
    code: str,
    message: str,
    details: Any = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body: dict[str, Any] = {"code": code, "message": message}
    if details is not None:
        body["details"] = jsonable_encoder(details)
    return JSONResponse(status_code=status_code, content={"error": body}, headers=headers)


def _code_for_status(status_code: int) -> str:
    if status_code in _STATUS_CODES:
        return _STATUS_CODES[status_code]
    try:
        return HTTPStatus(status_code).name
    except ValueError:
        return "HTTP_ERROR"


def _phrase_for_status(status_code: int) -> str:
    try:
        return HTTPStatus(status_code).phrase
    except ValueError:
        return "Request failed"


# Starlette types handlers as (Request, Exception); cast() narrows to the registered exception class.


async def app_error_handler(_: Request, exc: Exception) -> JSONResponse:
    err = cast(AppError, exc)
    return error_response(err.status_code, err.code, err.message, err.details, err.headers)


async def http_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    err = cast(StarletteHTTPException, exc)
    message = err.detail if isinstance(err.detail, str) and err.detail else _phrase_for_status(err.status_code)
    return error_response(err.status_code, _code_for_status(err.status_code), message, headers=err.headers)


async def validation_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    errors = cast(RequestValidationError, exc).errors()
    # Keep only stable, serializable fields (raw "ctx"/"input" may hold exceptions or user data).
    details = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in errors]
    return error_response(
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        "VALIDATION_ERROR",
        "Request validation failed",
        details,
    )


async def client_disconnect_handler(request: Request, _: Exception) -> JSONResponse:
    # The client went away while sending the body (an upload cancelled in the UI, a proxy cutting the request):
    # nothing failed on our side, so no 500 and no traceback. Nobody reads this response.
    logger.info("Client disconnected during %s %s", request.method, request.url.path)
    return error_response(status.HTTP_400_BAD_REQUEST, "CLIENT_DISCONNECTED", "The request body was not fully received")


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    # One line, no traceback: Starlette re-raises after this handler and uvicorn logs the full traceback.
    logger.error("Unhandled %s on %s %s", type(exc).__name__, request.method, request.url.path)
    return error_response(status.HTTP_500_INTERNAL_SERVER_ERROR, "INTERNAL_ERROR", "Internal server error")


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(ClientDisconnect, client_disconnect_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
