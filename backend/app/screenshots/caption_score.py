"""Caption Score per screenshot (plan section 22.4): has a caption, short headline, readable size, keyword in it.

Pure: works on one screenshot's result. Benefit-first wording needs language understanding and waits for the AI
caption suggestions (Phase 10).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from app.ocr.layout import reference_side
from app.ocr.thresholds import (
    CAPTION_MEDIUM_WORDS,
    CAPTION_READABLE_SIZE_RATIO,
    CAPTION_SHORT_WORDS,
    HEADLINE_MIN_SIZE_RATIO,
)
from app.schemas.screenshots import CaptionScore, CaptionScoreItem, ScreenshotLine

ITEM_POINTS = 25
PARTIAL_POINTS = 15
LOW_POINTS = 5


@dataclass(frozen=True, slots=True)
class CaptionInput:
    headline: str
    lines: Sequence[ScreenshotLine]
    width: int
    height: int
    has_targets: bool
    target_found: bool


def headline_char_width_ratio(lines: Sequence[ScreenshotLine], width: int, height: int) -> float | None:
    """Mean character width of the headline lines over the reference side; None without headline lines."""
    headline = [line for line in lines if line.role == "headline" and line.text.strip()]
    chars = sum(len(line.text.replace(" ", "")) for line in headline)
    reference = reference_side(width, height)
    if not headline or chars == 0 or reference <= 0:
        return None
    return sum(line.box[2] for line in headline) / chars / reference


def _item(item_id: str, label: str, points: int, message: str, *, checked: bool = True) -> CaptionScoreItem:
    if not checked:
        status = "notChecked"
    elif points >= ITEM_POINTS:
        status = "pass"
    elif points > 0:
        status = "partial"
    else:
        status = "fail"
    return CaptionScoreItem(
        id=item_id, label=label, points=points if checked else 0, max=ITEM_POINTS, status=status, message=message
    )


def caption_score(data: CaptionInput) -> CaptionScore:
    items: list[CaptionScoreItem] = []
    headline = data.headline.strip()
    if not headline:
        items = [
            _item("hasCaption", "Has a caption", 0, "No caption found. Add a short headline above or below the phone."),
            _item("shortHeadline", "Short headline", 0, "No headline to measure."),
            _item("readableSize", "Readable size", 0, "No headline to measure."),
        ]
    else:
        items.append(_item("hasCaption", "Has a caption", ITEM_POINTS, "The screenshot has a caption headline."))
        words = len(headline.split())
        if words <= CAPTION_SHORT_WORDS:
            points, message = ITEM_POINTS, f"{words} words: easy to read at a glance."
        elif words <= CAPTION_MEDIUM_WORDS:
            points, message = PARTIAL_POINTS, f"{words} words. Aim for {CAPTION_SHORT_WORDS} or fewer."
        else:
            points, message = (
                LOW_POINTS,
                f"{words} words is long for a thumbnail. Cut it to {CAPTION_SHORT_WORDS} or fewer.",
            )
        items.append(_item("shortHeadline", "Short headline", points, message))
        ratio = headline_char_width_ratio(data.lines, data.width, data.height)
        if ratio is None:
            items.append(
                _item("readableSize", "Readable size", 0, "The headline size could not be measured.", checked=False)
            )
        elif ratio >= CAPTION_READABLE_SIZE_RATIO:
            items.append(_item("readableSize", "Readable size", ITEM_POINTS, "Large enough to read in search results."))
        elif ratio >= HEADLINE_MIN_SIZE_RATIO:
            items.append(
                _item(
                    "readableSize", "Readable size", PARTIAL_POINTS, "Readable, but larger text reads better in search."
                )
            )
        else:
            items.append(
                _item(
                    "readableSize", "Readable size", LOW_POINTS, "Small text: hard to read on a phone. Make it bigger."
                )
            )

    if not data.has_targets:
        items.append(_item("keyword", "Keyword in caption", 0, "Add target keywords to check this.", checked=False))
    elif data.target_found:
        items.append(_item("keyword", "Keyword in caption", ITEM_POINTS, "A target keyword is in the caption."))
    else:
        items.append(_item("keyword", "Keyword in caption", 0, "No target keyword in the caption."))

    checked = [item for item in items if item.status != "notChecked"]
    earned = sum(item.points for item in checked)
    checked_max = sum(item.max for item in checked)
    total = round(earned / checked_max * 100) if checked_max else 0
    return CaptionScore(total=total, earned=earned, checked_max=checked_max, items=items)
