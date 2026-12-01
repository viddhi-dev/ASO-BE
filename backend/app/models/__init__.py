"""SQLAlchemy ORM models. Import every model here: Alembic only sees tables registered on Base.metadata."""

from app.models.job import Job
from app.models.lead import Lead
from app.models.report import Report
from app.models.screenshot import Screenshot

__all__ = ["Job", "Lead", "Report", "Screenshot"]
