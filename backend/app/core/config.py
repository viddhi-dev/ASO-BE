"""Application settings, read from environment variables."""

from functools import lru_cache
from ipaddress import IPv4Network, IPv6Network, ip_network
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

AppEnv = Literal["development", "test", "staging", "production"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """Runtime configuration. Field names map 1:1 to env vars (no prefix, case-insensitive).

    APP_ENV, connection URLs and credentials have no defaults on purpose: a missing value fails fast at
    startup (a missing APP_ENV must never fall back to "development" and switch on the API docs).
    """

    model_config = SettingsConfigDict(case_sensitive=False, extra="ignore")

    app_env: AppEnv
    app_version: str = "0.1.0"
    log_level: LogLevel = "INFO"

    database_url: str
    redis_url: str

    s3_endpoint_url: str | None = None  # None -> AWS S3; set to the MinIO URL in development
    s3_access_key: str
    s3_secret_key: SecretStr
    s3_bucket: str = "aso-screenshots"
    s3_region: str = "us-east-1"

    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)

    ai_provider: str = "gemini"
    gemini_api_key: SecretStr = SecretStr("")

    # Requests per client IP per minute for POST /api/v1/keyword-density/analyze (plan section 8).
    rate_limit_analyze_per_min: int = Field(default=60, ge=1)
    # Tool 2 limits per client IP (plan section 20). Defaults are the production values; docker-compose.yml
    # raises uploads and OCR jobs for local testing.
    rate_limit_apps_search_per_min: int = Field(default=30, ge=1)
    rate_limit_apps_resolve_per_min: int = Field(default=30, ge=1)
    # Tool 1 app audit and competitor compare: each one reads store pages (compare up to 5 apps), so per hour.
    rate_limit_app_audit_per_hour: int = Field(default=20, ge=1)
    rate_limit_compare_per_hour: int = Field(default=20, ge=1)
    rate_limit_uploads_per_hour: int = Field(default=60, ge=1)
    rate_limit_ocr_jobs_per_hour: int = Field(default=10, ge=1)
    # Job status polling: generous, it only stops a runaway client.
    rate_limit_job_status_per_min: int = Field(default=600, ge=1)

    # OCR engine the worker uses (app/ocr/engine.py). "rapid" is the real one (RapidOCR, installed only in the
    # worker image, which sets it); "fake" is deterministic and needs no models (tests, API image).
    ocr_engine: Literal["fake", "rapid"] = "fake"
    # CPU threads of one OCR inference (ONNX Runtime intra-op). The spike measured 4 on a 4-core host.
    ocr_threads: int = Field(default=4, ge=1, le=64)
    # Screenshot jobs one worker process runs at once. OCR itself runs one image at a time per process, so a
    # second job only overlaps its downloads; each job adds about 100 MB (decoded images).
    worker_max_jobs: int = Field(default=2, ge=1, le=16)
    # Screenshot jobs queued or running at once, over all clients. Above it POST /screenshots/jobs answers
    # 503 QUEUE_BUSY: one worker reads about one 10-image job per 15-30 s, so a deeper queue would outlast the
    # UI's 2-minute polling. Raise it with the number of workers.
    max_queued_screenshot_jobs: int = Field(default=6, ge=1)

    # Client IP for rate limits (app/core/rate_limit.py). Both empty in development: the TCP peer is the client.
    # TRUSTED_PROXY_IPS: comma-separated IPs/CIDRs of the reverse proxies in front of the api (the Next.js server).
    # TRUSTED_CLIENT_IP_HEADER: header that the edge sets to the real client IP, e.g. "cf-connecting-ip" behind
    # Cloudflare. It is believed only when the TCP peer is a trusted proxy.
    trusted_proxy_ips: Annotated[list[IPv4Network | IPv6Network], NoDecode] = Field(default_factory=list)
    trusted_client_ip_header: str = ""

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("s3_endpoint_url", mode="before")
    @classmethod
    def _empty_endpoint_is_none(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_cors_origins(cls, value: object) -> object:
        # Env var is a comma-separated list: "http://localhost:3100,https://example.com"
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("trusted_proxy_ips", mode="before")
    @classmethod
    def _split_trusted_proxies(cls, value: object) -> object:
        if isinstance(value, str):
            return [ip_network(item.strip(), strict=False) for item in value.split(",") if item.strip()]
        return value

    @field_validator("trusted_client_ip_header", mode="before")
    @classmethod
    def _lower_header_name(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # required fields come from the environment
