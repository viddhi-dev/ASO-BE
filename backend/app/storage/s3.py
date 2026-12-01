"""S3-compatible storage client (MinIO in development, S3/R2 in production).

boto3 is blocking, so every network call goes through asyncio.to_thread. boto3 clients are thread-safe.
"""

import asyncio
from typing import Any

import boto3
from botocore.config import Config

from app.core.config import Settings

# Readiness probe budget: one attempt, 1 s connect + 1 s read. The probe's asyncio timeout must stay above
# this, so the worker thread is done by the time the probe gives up (an abandoned to_thread call keeps running).
PROBE_CONNECT_TIMEOUT_SECONDS = 1
PROBE_READ_TIMEOUT_SECONDS = 1
PROBE_MAX_ATTEMPTS = 1


def _build_client(settings: Settings, *, connect_timeout: float, read_timeout: float, total_attempts: int) -> Any:
    session = boto3.session.Session()
    return session.client(
        "s3",
        endpoint_url=settings.s3_endpoint_url,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key.get_secret_value(),
        region_name=settings.s3_region,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},  # MinIO needs path-style URLs
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            # total_max_attempts counts the first try; botocore's "max_attempts" would count retries only.
            retries={"total_max_attempts": total_attempts, "mode": "standard"},
        ),
    )


def create_s3_client(settings: Settings) -> Any:
    """Client for regular storage work (uploads, downloads). No network call happens here."""
    return _build_client(settings, connect_timeout=2, read_timeout=5, total_attempts=3)


def create_s3_probe_client(settings: Settings) -> Any:
    """Client for the readiness probe: tight timeouts, no retries. No network call happens here."""
    return _build_client(
        settings,
        connect_timeout=PROBE_CONNECT_TIMEOUT_SECONDS,
        read_timeout=PROBE_READ_TIMEOUT_SECONDS,
        total_attempts=PROBE_MAX_ATTEMPTS,
    )


async def head_bucket(client: Any, bucket: str) -> None:
    """Raise if the bucket is missing or unreachable."""
    await asyncio.to_thread(client.head_bucket, Bucket=bucket)
