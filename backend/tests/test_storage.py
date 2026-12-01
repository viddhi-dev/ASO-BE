"""S3 client configuration (no network call is made)."""

from app.api.v1.health import CHECK_TIMEOUT_SECONDS
from app.core.config import get_settings
from app.storage.s3 import create_s3_probe_client


def test_probe_client_finishes_inside_the_readiness_timeout() -> None:
    # asyncio.wait_for cannot stop a to_thread call, so boto3's own worst case must end before the check gives up.
    config = create_s3_probe_client(get_settings()).meta.config
    attempts = config.retries["total_max_attempts"]

    worst_case = (config.connect_timeout + config.read_timeout) * attempts

    assert attempts == 1
    assert worst_case < CHECK_TIMEOUT_SECONDS
