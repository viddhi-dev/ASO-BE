"""Leads (plan section 22.7): an email given for an export or a "full audit" request. Personal data: never logged."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, CheckConstraint, DateTime, String, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.types import JsonDocument, utc_now

LEAD_PURPOSES = ("export_csv", "export_pdf", "share", "expert_audit")


class Lead(Base):
    __tablename__ = "leads"
    __table_args__ = (
        CheckConstraint("purpose IN ('export_csv', 'export_pdf', 'share', 'expert_audit')", name="purpose"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(254), index=True)
    consent_marketing: Mapped[bool] = mapped_column(Boolean, default=False)
    purpose: Mapped[str] = mapped_column(String(16))
    tool: Mapped[str] = mapped_column(String(32))
    app_url: Mapped[str | None] = mapped_column(String(500))
    message: Mapped[str | None] = mapped_column(Text)
    utm_json: Mapped[dict[str, Any] | None] = mapped_column(JsonDocument)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, server_default=func.now(), index=True
    )
