"""Object storage interface and its S3 implementation (MinIO in development, Cloudflare R2 in production).

Only plain S3 calls through boto3 (decision 18), so switching providers is an env change. boto3 is blocking:
every call runs in a thread, and the client's own timeouts bound it (app/storage/s3.py).
"""

import asyncio
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Protocol

from botocore.exceptions import ClientError

UPLOADS_PREFIX = "uploads/"
STORE_PREFIX = "store/"
# S3 DeleteObjects takes at most 1,000 keys per call.
DELETE_BATCH_SIZE = 1000


class ObjectNotFoundError(Exception):
    """No object under this key (deleted, expired, or never stored)."""


class ObjectStorage(Protocol):
    async def put(self, key: str, data: bytes, *, content_type: str) -> None: ...

    async def get(self, key: str) -> bytes: ...

    async def delete(self, keys: Sequence[str]) -> None: ...

    async def list_older_than(self, prefix: str, cutoff: datetime) -> list[str]: ...


def upload_key(upload_id: str, extension: str) -> str:
    return f"{UPLOADS_PREFIX}{upload_id}.{extension}"


def store_image_key(screenshot_id: str, extension: str) -> str:
    return f"{STORE_PREFIX}{screenshot_id}.{extension}"


class S3ObjectStorage:
    def __init__(self, client: Any, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    async def put(self, key: str, data: bytes, *, content_type: str) -> None:
        await asyncio.to_thread(
            self._client.put_object, Bucket=self._bucket, Key=key, Body=data, ContentType=content_type
        )

    def _get_sync(self, key: str) -> bytes:
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=key)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in {"NoSuchKey", "404", "NotFound"}:
                raise ObjectNotFoundError(key) from exc
            raise
        body = response["Body"]
        try:
            return body.read()
        finally:
            body.close()

    async def get(self, key: str) -> bytes:
        return await asyncio.to_thread(self._get_sync, key)

    def _delete_sync(self, keys: Sequence[str]) -> None:
        for start in range(0, len(keys), DELETE_BATCH_SIZE):
            batch = keys[start : start + DELETE_BATCH_SIZE]
            self._client.delete_objects(
                Bucket=self._bucket, Delete={"Objects": [{"Key": key} for key in batch], "Quiet": True}
            )

    async def delete(self, keys: Sequence[str]) -> None:
        if keys:
            await asyncio.to_thread(self._delete_sync, list(keys))

    def _list_sync(self, prefix: str, cutoff: datetime) -> list[str]:
        keys: list[str] = []
        paginator = self._client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self._bucket, Prefix=prefix):
            keys.extend(item["Key"] for item in page.get("Contents", []) if item["LastModified"] < cutoff)
        return keys

    async def list_older_than(self, prefix: str, cutoff: datetime) -> list[str]:
        """Keys under `prefix` last written before `cutoff` (an aware datetime, like S3's LastModified)."""
        return await asyncio.to_thread(self._list_sync, prefix, cutoff)
