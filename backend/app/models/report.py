"""Saved tool results (Tool 2 screenshot reports now; Tool 1 audits and shared links later)."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Integer, String, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.models.types import JsonDocument, utc_now


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    # Public link id (/tools/r/[shareId]); set only when a report is shared (later phase).
    share_id: Mapped[str | None] = mapped_column(String(32), unique=True)
    tool: Mapped[str] = mapped_column(String(32))
    store: Mapped[str | None] = mapped_column(String(16))
    country: Mapped[str | None] = mapped_column(String(2))
    input_json: Mapped[dict[str, Any]] = mapped_column(JsonDocument)
    result_json: Mapped[dict[str, Any]] = mapped_column(JsonDocument)
    score: Mapped[int | None] = mapped_column(Integer)
    score_version: Mapped[str | None] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, server_default=func.now(), index=True
    )
