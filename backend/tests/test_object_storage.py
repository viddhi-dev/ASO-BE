"""S3ObjectStorage on a stubbed boto3 client (botocore Stubber): the exact S3 calls, no network."""

from datetime import UTC, datetime, timedelta
from io import BytesIO

import pytest
from botocore.response import StreamingBody
from botocore.stub import ANY, Stubber

from app.core.config import get_settings
from app.storage.objects import DELETE_BATCH_SIZE, ObjectNotFoundError, S3ObjectStorage, store_image_key, upload_key
from app.storage.s3 import create_s3_client

BUCKET = "test-bucket"


@pytest.fixture
def stubbed() -> tuple[S3ObjectStorage, Stubber]:
    client = create_s3_client(get_settings())
    stubber = Stubber(client)
    stubber.activate()
    return S3ObjectStorage(client, BUCKET), stubber


def test_keys() -> None:
    assert upload_key("abc", "png") == "uploads/abc.png"
    assert store_image_key("abc", "jpg") == "store/abc.jpg"


async def test_put_and_get(stubbed: tuple[S3ObjectStorage, Stubber]) -> None:
    storage, stubber = stubbed
    stubber.add_response(
        "put_object", {}, {"Bucket": BUCKET, "Key": "uploads/a.png", "Body": b"img", "ContentType": "image/png"}
    )
    stubber.add_response(
        "get_object", {"Body": StreamingBody(BytesIO(b"img"), 3)}, {"Bucket": BUCKET, "Key": "uploads/a.png"}
    )

    await storage.put("uploads/a.png", b"img", content_type="image/png")

    assert await storage.get("uploads/a.png") == b"img"
    stubber.assert_no_pending_responses()


async def test_missing_object(stubbed: tuple[S3ObjectStorage, Stubber]) -> None:
    storage, stubber = stubbed
    stubber.add_client_error("get_object", service_error_code="NoSuchKey", http_status_code=404)

    with pytest.raises(ObjectNotFoundError):
        await storage.get("uploads/gone.png")


async def test_delete_in_batches(stubbed: tuple[S3ObjectStorage, Stubber]) -> None:
    storage, stubber = stubbed
    keys = [f"uploads/{index}.png" for index in range(DELETE_BATCH_SIZE + 1)]
    for batch in (keys[:DELETE_BATCH_SIZE], keys[DELETE_BATCH_SIZE:]):
        stubber.add_response(
            "delete_objects",
            {},
            {"Bucket": BUCKET, "Delete": {"Objects": [{"Key": key} for key in batch], "Quiet": True}},
        )

    await storage.delete(keys)
    await storage.delete([])  # nothing to send

    stubber.assert_no_pending_responses()


async def test_list_older_than(stubbed: tuple[S3ObjectStorage, Stubber]) -> None:
    storage, stubber = stubbed
    now = datetime.now(UTC)
    stubber.add_response(
        "list_objects_v2",
        {
            "Contents": [
                {"Key": "uploads/old.png", "LastModified": now - timedelta(days=8)},
                {"Key": "uploads/new.png", "LastModified": now},
            ],
            "IsTruncated": False,
        },
        {"Bucket": BUCKET, "Prefix": "uploads/"},
    )
    stubber.add_response("list_objects_v2", {"IsTruncated": False}, {"Bucket": BUCKET, "Prefix": ANY})

    assert await storage.list_older_than("uploads/", now - timedelta(days=7)) == ["uploads/old.png"]
    assert await storage.list_older_than("store/", now) == []
