"""Daily clean-up: delete Tool 2 rows and stored images older than 7 days (decision 18).

Objects are swept by age under their prefixes, not only by the rows that point at them, so an image whose
row was never written (a crash between the two) is deleted too. The bucket's own 7-day lifecycle rule
(minio-init in development; set the same on R2) is the second line.
"""

import logging
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.screenshots.repository import delete_expired, retention_cutoff, shared_retention_cutoff
from app.storage.objects import STORE_PREFIX, UPLOADS_PREFIX, ObjectStorage

logger = logging.getLogger(__name__)

EXPIRING_PREFIXES = (UPLOADS_PREFIX, STORE_PREFIX)


async def cleanup_expired(
    sessionmaker: async_sessionmaker[AsyncSession], storage: ObjectStorage, *, now: datetime | None = None
) -> dict[str, int]:
    cutoff = retention_cutoff(now)
    async with sessionmaker() as session:
        counts = await delete_expired(session, cutoff, shared_cutoff=shared_retention_cutoff(now))
    keys = [key for prefix in EXPIRING_PREFIXES for key in await storage.list_older_than(prefix, cutoff)]
    await storage.delete(keys)
    counts["objects"] = len(keys)
    logger.info("Expired data deleted (older than %s): %s", cutoff.isoformat(timespec="seconds"), counts)
    return counts
