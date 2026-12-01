"""Warnings of a screenshot report (plan section 20). Pure.

Apple has never published how its search uses screenshot text; ASO vendors report that it reads captions.
Messages therefore say "reported", never that it is confirmed (plan section 13).

Where captions do the most work depends on the store and the orientation: App Store search results show the
first three portrait screenshots but only the first landscape one; Google Play search results show no
screenshots, so there the first ones on the listing page count.
"""

from collections.abc import Sequence

from app.fetchers.base import StoreName
from app.ocr.thresholds import LOW_CONFIDENCE_THRESHOLD
from app.schemas.screenshots import ScreenshotResult, ScreenshotTarget, ScreenshotWarning

# Screenshots seen first: portrait screenshots in App Store search results (and above the fold on a listing).
SEARCH_RESULT_SCREENSHOTS = 3
# Landscape screenshots are shown one at a time.
LANDSCAPE_FIRST_SCREENSHOTS = 1

_SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def _join(indexes: Sequence[int]) -> str:
    names = [str(index) for index in indexes]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _per_screenshot(result: ScreenshotResult) -> ScreenshotWarning | None:
    index = result.index
    if result.status == "failed":
        reason = result.error.message if result.error else "unknown error"
        return ScreenshotWarning(
            code="SCREENSHOT_FAILED",
            severity="high",
            message=f"Screenshot {index} could not be read: {reason}",
            screenshot=index,
        )
    if not result.caption:
        return ScreenshotWarning(
            code="SCREENSHOT_NO_TEXT",
            severity="medium",
            message=f"Screenshot {index} has no caption text: this screenshot carries no keyword.",
            screenshot=index,
        )
    if result.confidence is not None and result.confidence < LOW_CONFIDENCE_THRESHOLD:
        percent = round(result.confidence * 100)
        return ScreenshotWarning(
            code="LOW_CONFIDENCE",
            severity="low",
            message=f"Screenshot {index} caption was read with {percent}% confidence: check the text by eye.",
            screenshot=index,
        )
    return None


def _landscape(results: Sequence[ScreenshotResult]) -> bool:
    """The set's orientation, from the first screenshot whose size is known (a failed download has none)."""
    first = next((result for result in results if result.width and result.height), None)
    return first is not None and first.width > first.height


def _placement_advice(store: StoreName | None, landscape: bool) -> tuple[int, str]:
    """How many leading screenshots count most, and why (the second half of the warning message)."""
    if landscape:
        where = "on the Google Play listing" if store == "play" else "in App Store search results"
        return (
            LANDSCAPE_FIRST_SCREENSHOTS,
            f"Landscape screenshots show one at a time {where}, so put it in screenshot 1.",
        )
    if store == "play":
        return SEARCH_RESULT_SCREENSHOTS, (
            "The first three screenshots are the ones people see first on the Google Play listing, "
            "so put it in one of them."
        )
    return SEARCH_RESULT_SCREENSHOTS, "The first three screenshots show in search results, so put it in one of them."


def _per_target(target: ScreenshotTarget, first: int, advice: str) -> ScreenshotWarning | None:
    if target.status == "missing":
        return ScreenshotWarning(
            code="TARGET_MISSING",
            severity="high",
            message=(
                f'Target keyword "{target.keyword}" is not in any screenshot caption. App Store search is reported '
                "to read screenshot captions, and captions help conversion in both stores."
            ),
            keyword=target.keyword,
        )
    if min(target.screenshots) > first:
        return ScreenshotWarning(
            code="TARGET_NOT_IN_FIRST_THREE",  # the code stays for landscape sets too, where it means screenshot 1
            severity="medium",
            message=f'Target keyword "{target.keyword}" is only in screenshot {_join(target.screenshots)}. {advice}',
            keyword=target.keyword,
        )
    return None


def screenshot_warnings(
    results: Sequence[ScreenshotResult], targets: Sequence[ScreenshotTarget], *, store: StoreName | None = None
) -> list[ScreenshotWarning]:
    """Screenshot warnings in index order, then target warnings; sorted high, medium, low (stable).

    store: the app's store (app jobs); None for uploads, which are advised like App Store screenshots.
    """
    first, advice = _placement_advice(store, _landscape(results))
    candidates = [_per_screenshot(result) for result in results]
    candidates += [_per_target(target, first, advice) for target in targets]
    return sorted((item for item in candidates if item is not None), key=lambda item: _SEVERITY_ORDER[item.severity])
