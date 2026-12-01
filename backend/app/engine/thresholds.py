"""Every density and limit threshold the engine judges text by, in one place.

These are ASO vendor and SEO rules of thumb, not rules that Apple or Google publish. Tune them here only:
the warnings, the target statuses and (later) the score all read these constants.
"""

from typing import Literal

type DensityLevel = Literal["high", "stuffing"]
type TargetStatus = Literal["missing", "low", "ok", "high", "stuffing"]

# Below this many words a single repeat swings density by several percent, so density is not judged.
MIN_WORDS_FOR_DENSITY_JUDGEMENT = 50
# A phrase must appear at least this often before it can be flagged as high density or stuffing.
MIN_COUNT_FOR_DENSITY_WARNING = 3

TARGET_OK_MIN_PERCENT = 1.0
HIGH_DENSITY_PERCENT = 3.0  # above this: "high" (also the top of the healthy 1-3% target range)
STUFFING_DENSITY_PERCENT = 5.0  # above this: "stuffing"

# A field at or above this share of its store limit is "near" the limit.
NEAR_LIMIT_RATIO = 0.9

# Each keyword table (1, 2 and 3 words) returns at most this many phrases.
MAX_PHRASES_PER_TABLE = 200


def is_judgeable(total_words: int) -> bool:
    return total_words >= MIN_WORDS_FOR_DENSITY_JUDGEMENT


def density_level(density_percent: float, count: int, total_words: int) -> DensityLevel | None:
    """Flag for one phrase in the keyword tables, or None when its density is fine (or not judgeable)."""
    if not is_judgeable(total_words) or count < MIN_COUNT_FOR_DENSITY_WARNING:
        return None
    if density_percent > STUFFING_DENSITY_PERCENT:
        return "stuffing"
    if density_percent > HIGH_DENSITY_PERCENT:
        return "high"
    return None


def target_status(density_percent: float, count: int, total_words: int) -> TargetStatus:
    """Density status of a target keyword. "high" and "stuffing" need the same minimum count as the warnings,
    so a status never claims over-use that no warning explains."""
    if count == 0:
        return "missing"
    if not is_judgeable(total_words):
        return "ok"
    if density_percent < TARGET_OK_MIN_PERCENT:
        return "low"
    if density_percent <= HIGH_DENSITY_PERCENT or count < MIN_COUNT_FOR_DENSITY_WARNING:
        return "ok"
    if density_percent <= STUFFING_DENSITY_PERCENT:
        return "high"
    return "stuffing"
