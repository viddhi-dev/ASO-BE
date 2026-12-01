"""Request body size cap: 413 PAYLOAD_TOO_LARGE before the body is parsed or rate-limited."""

from collections.abc import Iterator

from fastapi.testclient import TestClient

from app.core.body_limit import MAX_REQUEST_BODY_BYTES, MAX_UPLOAD_REQUEST_BODY_BYTES, BodySizeLimitMiddleware
from tests.fakes import FakeRedis
from tests.images import image_bytes

ANALYZE = "/api/v1/keyword-density/analyze"
TOO_LARGE = {"error": {"code": "PAYLOAD_TOO_LARGE", "message": "Request body too large"}}


def _chunks(total: int, size: int = 64 * 1024) -> Iterator[bytes]:
    sent = 0
    while sent < total:
        chunk = b" " * min(size, total - sent)
        sent += len(chunk)
        yield chunk


def test_declared_oversized_body_is_rejected_unread(client: TestClient, fake_redis: FakeRedis) -> None:
    body = b'{"mode": "paste", "text": "' + b"a" * MAX_REQUEST_BODY_BYTES + b'"}'

    response = client.post(ANALYZE, content=body, headers={"Content-Type": "application/json"})

    assert response.status_code == 413
    assert response.json() == TOO_LARGE
    assert response.headers["X-Content-Type-Options"] == "nosniff"  # security headers still apply
    assert fake_redis.counts == {}  # rejected before the route (and its rate limit) ran


def test_chunked_oversized_body_is_rejected(client: TestClient) -> None:
    response = client.post(
        ANALYZE, content=_chunks(MAX_REQUEST_BODY_BYTES + 1), headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 413
    assert response.json() == TOO_LARGE


def test_body_at_the_limit_passes_through(client: TestClient) -> None:
    padding = MAX_REQUEST_BODY_BYTES - len(b'{"mode": "paste", "text": "x"}')
    body = b'{"mode": "paste", "text": "x"}' + b" " * padding

    response = client.post(ANALYZE, content=body, headers={"Content-Type": "application/json"})

    assert len(body) == MAX_REQUEST_BODY_BYTES
    assert response.status_code == 200


def test_get_requests_are_unaffected(client: TestClient) -> None:
    assert client.get("/api/v1/keyword-density/config").status_code == 200


# --- Tool 2 upload route: 11 MiB cap on that route only -------------------------------------------------

UPLOADS = "/api/v1/screenshots/uploads"


def test_upload_route_allows_bodies_above_one_mib(tool_client: TestClient) -> None:
    # 1.5 MiB of padding after a valid PNG start: past the 1 MiB default, so the route itself answers.
    body = image_bytes() + b"\x00" * (MAX_REQUEST_BODY_BYTES // 2 * 3)

    response = tool_client.post(UPLOADS, files={"file": ("a.png", body, "image/png")})

    assert response.status_code != 413


def test_upload_route_rejects_bodies_above_its_cap(tool_client: TestClient) -> None:
    body = b"\x00" * (MAX_UPLOAD_REQUEST_BODY_BYTES + 1)

    response = tool_client.post(UPLOADS, files={"file": ("a.png", body, "image/png")})

    assert response.status_code == 413
    assert response.json() == TOO_LARGE  # the middleware's answer: the route never ran


def test_route_cap_is_exact_path_and_method() -> None:
    middleware = BodySizeLimitMiddleware(lambda scope, receive, send: None)  # type: ignore[arg-type,return-value]

    assert middleware._limit_for({"method": "POST", "path": UPLOADS}) == MAX_UPLOAD_REQUEST_BODY_BYTES
    assert middleware._limit_for({"method": "POST", "path": UPLOADS + "/"}) == MAX_REQUEST_BODY_BYTES
    assert middleware._limit_for({"method": "PUT", "path": UPLOADS}) == MAX_REQUEST_BODY_BYTES
    assert middleware._limit_for({"method": "POST", "path": ANALYZE}) == MAX_REQUEST_BODY_BYTES
