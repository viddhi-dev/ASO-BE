"""POST /api/v1/leads (plan section 22.7): the email asked for before an export, or a "full audit" request."""

import re
import uuid
from typing import Literal

from pydantic import Field, field_validator
from pydantic_core import PydanticCustomError

from app.schemas.keyword_density import CamelModel, StrictCamelModel

MAX_EMAIL_CHARS = 254
MAX_MESSAGE_CHARS = 2000
MAX_APP_URL_CHARS = 500
MAX_UTM_KEYS = 10
MAX_UTM_VALUE_CHARS = 200
# A practical check (one @, a dot in the domain, no spaces or angle brackets), not full RFC 5322: the address is
# only stored for a person to read.
EMAIL_PATTERN = re.compile(r"^[^@\s<>]{1,64}@[^@\s<>]+\.[^@\s<>.]{2,}$")

type LeadPurpose = Literal["export_csv", "export_pdf", "share", "expert_audit"]
# The tool the visitor used. The site also asks for an audit on pages without a tool: "website" (section 24.7).
type LeadSource = Literal[
    "keyword-density",
    "screenshot-text",
    "screenshot-resizer",
    "screenshot-compressor",
    "device-frames",
    "backgrounds",
    "localization",
    "sequence",
    "website",
]


class LeadRequest(StrictCamelModel):
    email: str = Field(max_length=MAX_EMAIL_CHARS)
    consent_marketing: bool = False
    purpose: LeadPurpose
    tool: LeadSource
    app_url: str | None = Field(default=None, max_length=MAX_APP_URL_CHARS)
    message: str | None = Field(default=None, max_length=MAX_MESSAGE_CHARS)
    utm: dict[str, str] | None = Field(default=None, max_length=MAX_UTM_KEYS)

    @field_validator("email")
    @classmethod
    def _email(cls, value: str) -> str:
        email = value.strip().lower()
        if not EMAIL_PATTERN.match(email):
            raise PydanticCustomError("email_invalid", "Enter a valid email address")
        return email

    @field_validator("app_url")
    @classmethod
    def _http_url(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        if not value.strip().lower().startswith(("https://", "http://")):
            raise PydanticCustomError("url_invalid", "appUrl must be an http(s) link")
        return value.strip()

    @field_validator("utm")
    @classmethod
    def _utm(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        if value is None:
            return None
        if any(len(key) > MAX_UTM_VALUE_CHARS or len(item) > MAX_UTM_VALUE_CHARS for key, item in value.items()):
            raise PydanticCustomError("utm_too_long", "UTM keys and values are at most 200 characters")
        return value


class LeadResponse(CamelModel):
    lead_id: uuid.UUID
