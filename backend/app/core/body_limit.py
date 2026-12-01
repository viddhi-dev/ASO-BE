"""Request body size cap, enforced before the body is parsed (413 PAYLOAD_TOO_LARGE).

FastAPI reads and parses the whole JSON body before route dependencies such as the rate limit run, so without
this a client could send unlimited multi-megabyte bodies. Pure ASGI: nothing is buffered here.
"""

import contextlib
from collections.abc import Mapping

from starlette import status
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.errors import error_response

# The largest valid request is about 50,000 characters of fields, at most 12 bytes each when JSON-escaped
# (a surrogate pair as two \uXXXX escapes): about 600 KB. 1 MiB leaves room and stops anything larger.
MAX_REQUEST_BODY_BYTES = 1024 * 1024
# The screenshot upload carries one image of up to 10 MiB plus the multipart framing. The route itself
# answers 413 for an image over 10 MiB; this cap only stops bodies that could never be valid.
MAX_UPLOAD_REQUEST_BODY_BYTES = 11 * 1024 * 1024
UPLOAD_PATH = "/api/v1/screenshots/uploads"

# (method, exact path) -> cap. Every other request gets MAX_REQUEST_BODY_BYTES.
ROUTE_BODY_LIMITS: Mapping[tuple[str, str], int] = {("POST", UPLOAD_PATH): MAX_UPLOAD_REQUEST_BODY_BYTES}


class _BodyTooLargeError(Exception):
    pass


class BodySizeLimitMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        max_bytes: int = MAX_REQUEST_BODY_BYTES,
        route_limits: Mapping[tuple[str, str], int] = ROUTE_BODY_LIMITS,
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.route_limits = dict(route_limits)

    def _limit_for(self, scope: Scope) -> int:
        # Exact match on the decoded path: "/uploads/" or any other spelling keeps the 1 MiB default.
        return self.route_limits.get((scope.get("method", ""), scope.get("path", "")), self.max_bytes)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        max_bytes = self._limit_for(scope)
        content_length = _content_length(scope)
        if content_length is not None and content_length > max_bytes:
            await self._reject(scope, receive, send)
            return

        # Chunked or understated bodies: count what actually arrives.
        received = 0
        too_large = False
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received, too_large
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > max_bytes:
                    too_large = True
                    raise _BodyTooLargeError
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal response_started
            if too_large:
                return  # the app's own error for the aborted read is replaced by the 413 below
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        with contextlib.suppress(_BodyTooLargeError):  # raised through the app when it did not catch it
            await self.app(scope, limited_receive, guarded_send)
        if too_large and not response_started:
            await self._reject(scope, receive, send)

    @staticmethod
    async def _reject(scope: Scope, receive: Receive, send: Send) -> None:
        response = error_response(status.HTTP_413_CONTENT_TOO_LARGE, "PAYLOAD_TOO_LARGE", "Request body too large")
        await response(scope, receive, send)


def _content_length(scope: Scope) -> int | None:
    for name, value in scope["headers"]:
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None  # the HTTP server rejects a malformed header itself
    return None
