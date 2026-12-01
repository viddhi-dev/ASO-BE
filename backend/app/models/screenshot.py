"""Stored screenshot images: uploads and downloaded store screenshots (object storage key + image facts)."""

import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, Integer, String, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.types import utc_now

SCREENSHOT_SOURCES = ("upload", "store")


class Screenshot(Base):
    __tablename__ = "screenshots"
    __table_args__ = (CheckConstraint("source IN ('upload', 'store')", name="source"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    source: Mapped[str] = mapped_column(String(16))
    storage_key: Mapped[str] = mapped_column(String(255))
    source_url: Mapped[str | None] = mapped_column(Text)  # store image URL; None for uploads
    content_type: Mapped[str] = mapped_column(String(32))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    bytes: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, server_default=func.now(), index=True
    )
