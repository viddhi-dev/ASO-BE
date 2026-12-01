"""ASO Text Score 0-100 for one store listing, with a prioritized fix list (plan sections 4.3 and 21).

The primary keyword is the first target keyword; the others are secondary. An item whose input is missing
(no target keyword, no App Store keyword field, screenshots until Phase 4) is "notChecked": it earns nothing
and is left out of the maximum, so total = earned / checked max * 100. The weights are rules of thumb; change
them here and bump SCORE_VERSION, so stored reports keep saying which rules they were scored by.
"""

from collections.abc import Mapping, Sequence

from app.engine.results import (
    AsoScore,
    DensityWarning,
    FieldStat,
    ScoreFix,
    ScoreItem,
    ScoreStatus,
    Severity,
    TargetStat,
    WasteCheck,
)
from app.engine.stores import KEYWORD_FIELD, Store
from app.engine.thresholds import (
    HIGH_DENSITY_PERCENT,
    MIN_WORDS_FOR_DENSITY_JUDGEMENT,
    STUFFING_DENSITY_PERCENT,
    TARGET_OK_MIN_PERCENT,
)
from app.engine.waste import DUPLICATE_CODES

# "2" (Phase 4): the App Store screenshot item is checked when screenshot captions are sent.
SCORE_VERSION = "2"
MAX_POINTS = 100
# App Store screenshot item: the main keyword in one of the first screenshots' captions earns it in full; only a
# secondary keyword there, or the main keyword later, earns this share.
SCREENSHOT_ITEM_POINTS = 10
FIRST_SCREENSHOTS = 3
PARTIAL_SCREENSHOT_SHARE = 0.5

# Play: character use earns points per field from these lengths (title of 30, short of 80, full of 4,000).
PLAY_TITLE_GOOD_CHARS = 25
PLAY_SHORT_GOOD_CHARS = 70
PLAY_FULL_GOOD_CHARS = 2500
# App Store: name and subtitle (30 each) and keyword field (100).
APP_STORE_NAME_GOOD_CHARS = 25
APP_STORE_SUBTITLE_GOOD_CHARS = 25
KEYWORD_FIELD_GOOD_CHARS = 90
DUPLICATE_PENALTY_POINTS = 5
# Full description density between 3 % and 5 % keeps at least this share of the item's points.
HIGH_DENSITY_FLOOR_SHARE = 0.5
# A description too short to judge density earns this share when it mentions the primary keyword.
SHORT_DESCRIPTION_SHARE = 0.5

# Fix priority from the points an item lost.
HIGH_PRIORITY_LOST = 15
MEDIUM_PRIORITY_LOST = 8

_PRIORITY_ORDER: dict[Severity, int] = {"high": 0, "medium": 1, "low": 2}


class _Builder:
    """Collects items and their fixes."""

    def __init__(self) -> None:
        self.items: list[ScoreItem] = []
        self.fixes: list[ScoreFix] = []

    def add(self, item_id: str, label: str, max_points: int, points: float, message: str, fix: str | None) -> None:
        points = round(min(max(points, 0.0), max_points), 1)
        status: ScoreStatus = "pass" if points >= max_points else "fail" if points == 0 else "partial"
        self.items.append(ScoreItem(item_id, label, points, max_points, status, message))
        lost = round(max_points - points, 1)
        if lost > 0 and fix:
            self.fixes.append(ScoreFix(item_id, _priority(lost), lost, fix))

    def not_checked(self, item_id: str, label: str, max_points: int, message: str, fix: str | None) -> None:
        self.items.append(ScoreItem(item_id, label, 0.0, max_points, "notChecked", message))
        if fix:
            self.fixes.append(ScoreFix(item_id, "low", 0.0, fix))

    def result(self, primary: str | None) -> AsoScore:
        checked = [item for item in self.items if item.status != "notChecked"]
        checked_max = sum(item.max for item in checked)
        earned = round(sum(item.points for item in checked), 1)
        total = round(earned / checked_max * MAX_POINTS) if checked_max else 0
        fixes = sorted(self.fixes, key=lambda fix: (_PRIORITY_ORDER[fix.priority], -fix.points_lost))
        return AsoScore(SCORE_VERSION, total, earned, checked_max, MAX_POINTS, primary, self.items, fixes)


def _priority(lost: float) -> Severity:
    if lost >= HIGH_PRIORITY_LOST:
        return "high"
    if lost >= MEDIUM_PRIORITY_LOST:
        return "medium"
    return "low"


def _in(target: TargetStat, field_key: str) -> bool:
    return target.fields.get(field_key, 0) > 0


def _share(length: int, good: int) -> float:
    return 1.0 if length >= good else 0.0


def full_description_points(count: int, words: int, max_points: int) -> float:
    """Points for the primary keyword's density inside the full description (Play)."""
    if words == 0 or count == 0:
        return 0.0
    if words < MIN_WORDS_FOR_DENSITY_JUDGEMENT:
        return max_points * SHORT_DESCRIPTION_SHARE
    density = count / words * 100
    if density < TARGET_OK_MIN_PERCENT:
        return max_points * density / TARGET_OK_MIN_PERCENT
    if density <= HIGH_DENSITY_PERCENT:
        return float(max_points)
    if density <= STUFFING_DENSITY_PERCENT:
        over = (density - HIGH_DENSITY_PERCENT) / (STUFFING_DENSITY_PERCENT - HIGH_DENSITY_PERCENT)
        return max_points * (1 - over * (1 - HIGH_DENSITY_FLOOR_SHARE))
    return 0.0


def _no_target(builder: _Builder, item_id: str, label: str, max_points: int) -> None:
    builder.not_checked(
        item_id,
        label,
        max_points,
        "Add a target keyword to check this.",
        "Add your main keyword as the first target keyword, so the score can check where you use it.",
    )


def _play(
    builder: _Builder,
    lengths: Mapping[str, int],
    words: Mapping[str, int],
    primary: TargetStat | None,
    secondary: Sequence[TargetStat],
    stuffing: bool,
) -> None:
    if primary is None:
        _no_target(builder, "titleKeyword", "Main keyword in title", 25)
        _no_target(builder, "shortDescriptionKeyword", "Main keyword in short description", 15)
        _no_target(builder, "fullDescriptionDensity", "Main keyword density in full description", 20)
    else:
        kw = primary.keyword
        in_title = _in(primary, "title")
        builder.add(
            "titleKeyword",
            "Main keyword in title",
            25,
            25 if in_title else 0,
            f'"{kw}" is in the title.' if in_title else f'"{kw}" is not in the title.',
            f'Put "{kw}" in the title. It is the strongest ranking signal on Google Play.',
        )
        in_short = _in(primary, "shortDescription")
        builder.add(
            "shortDescriptionKeyword",
            "Main keyword in short description",
            15,
            15 if in_short else 0,
            f'"{kw}" is in the short description.' if in_short else f'"{kw}" is not in the short description.',
            f'Use "{kw}" in the short description (80 characters, indexed by Google Play).',
        )
        count = primary.fields.get("fullDescription", 0)
        full_words = words.get("fullDescription", 0)
        points = full_description_points(count, full_words, 20)
        density = round(count / full_words * 100, 2) if full_words else 0.0
        if full_words == 0:
            message, fix = "The full description is empty.", f'Write a full description that uses "{kw}" naturally.'
        elif count == 0:
            message, fix = (
                f'"{kw}" is not in the full description.',
                f'Use "{kw}" in the full description, 1-3% of words.',
            )
        elif full_words < MIN_WORDS_FOR_DENSITY_JUDGEMENT:
            message = f'"{kw}" is in the full description, but it is too short to judge density.'
            fix = "Write a longer full description (2,500+ characters) that uses your keyword 1-3% of the time."
        elif density < TARGET_OK_MIN_PERCENT:
            message, fix = (
                f'"{kw}" is {density:g}% of the full description.',
                f'Use "{kw}" a little more: aim for 1-3%.',
            )
        elif density <= HIGH_DENSITY_PERCENT:
            message, fix = f'"{kw}" is {density:g}% of the full description, in the 1-3% range.', None
        else:
            message = f'"{kw}" is {density:g}% of the full description.'
            fix = f'Use "{kw}" less often in the full description: above 3% reads as repetitive, above 5% as stuffing.'
        builder.add("fullDescriptionDensity", "Main keyword density in full description", 20, points, message, fix)

    if not secondary:
        builder.not_checked(
            "secondaryKeywords",
            "Secondary keywords covered",
            15,
            "Add more target keywords to check this.",
            "Add 2-5 secondary target keywords to see if your listing covers them.",
        )
    else:
        missing = [target.keyword for target in secondary if target.count == 0]
        covered = len(secondary) - len(missing)
        builder.add(
            "secondaryKeywords",
            "Secondary keywords covered",
            15,
            15 * covered / len(secondary),
            f"{covered} of {len(secondary)} secondary keywords are in the listing.",
            "Add the missing secondary keywords: " + ", ".join(f'"{kw}"' for kw in missing) + "." if missing else None,
        )

    builder.add(
        "noStuffing",
        "No keyword stuffing",
        10,
        0 if stuffing else 10,
        "A keyword is used too often (over 5% of words)." if stuffing else "No keyword is over 5% of words.",
        "Cut repeats of the over-used keyword (see the warnings). Google Play can penalize keyword stuffing.",
    )

    parts = [
        ("Title", lengths.get("title", 0), PLAY_TITLE_GOOD_CHARS, 30),
        ("Short description", lengths.get("shortDescription", 0), PLAY_SHORT_GOOD_CHARS, 80),
        ("Full description", lengths.get("fullDescription", 0), PLAY_FULL_GOOD_CHARS, 4000),
    ]
    _length_item(builder, "characterUse", "Character use", 15, parts)


def _length_item(
    builder: _Builder, item_id: str, label: str, max_points: int, parts: Sequence[tuple[str, int, int, int]]
) -> None:
    each = max_points / len(parts)
    points = sum(each * _share(length, good) for _, length, good, _ in parts)
    short = [(name, length, good, limit) for name, length, good, limit in parts if length < good]
    message = (
        "Every field uses most of its space."
        if not short
        else "; ".join(f"{name} {length}/{limit} characters" for name, length, _, limit in short) + "."
    )
    fix = (
        "Use more of the space: "
        + "; ".join(f"{name.lower()} to {good}+ characters" for name, _, good, _ in short)
        + "."
        if short
        else None
    )
    builder.add(item_id, label, max_points, points, message, fix)


def _app_store(
    builder: _Builder,
    lengths: Mapping[str, int],
    primary: TargetStat | None,
    secondary: Sequence[TargetStat],
    waste: WasteCheck | None,
    keyword_field_given: bool,
    screenshot_hits: Mapping[str, Sequence[int]] | None,
) -> None:
    if primary is None:
        _no_target(builder, "nameKeyword", "Main keyword in app name", 30)
        _no_target(builder, "subtitleKeyword", "Keyword in subtitle", 20)
    else:
        kw = primary.keyword
        in_name = _in(primary, "title")
        builder.add(
            "nameKeyword",
            "Main keyword in app name",
            30,
            30 if in_name else 0,
            f'"{kw}" is in the app name.' if in_name else f'"{kw}" is not in the app name.',
            f'Put "{kw}" in the app name. It carries the most weight in App Store search.',
        )
        in_subtitle = [target.keyword for target in (primary, *secondary) if _in(target, "subtitle")]
        builder.add(
            "subtitleKeyword",
            "Keyword in subtitle",
            20,
            20 if in_subtitle else 0,
            f'The subtitle has "{in_subtitle[0]}".'
            if in_subtitle
            else "The subtitle has none of your target keywords.",
            "Use your main or a secondary keyword in the subtitle (30 characters, indexed by Apple).",
        )

    keyword_chars = lengths.get(KEYWORD_FIELD, 0)
    if not keyword_field_given:
        builder.not_checked(
            "keywordFieldUse",
            "Keyword field use",
            15,
            "Apple keeps the keyword field private. Type yours in to check it.",
            "Type your keyword field (from App Store Connect) to check its use and waste.",
        )
    else:
        builder.add(
            "keywordFieldUse",
            "Keyword field use",
            15,
            15 * min(keyword_chars / KEYWORD_FIELD_GOOD_CHARS, 1.0),
            f"The keyword field uses {keyword_chars} of 100 characters.",
            f"Fill the keyword field to {KEYWORD_FIELD_GOOD_CHARS}+ of 100 characters with new keywords.",
        )

    duplicates = [issue for issue in (waste.issues if waste else []) if issue.code in DUPLICATE_CODES]
    words = sorted({issue.word for issue in duplicates if issue.word})
    builder.add(
        "noDuplicates",
        "No duplicate words",
        15,
        15 - DUPLICATE_PENALTY_POINTS * len(duplicates),
        "No word repeats across the app name, subtitle and keyword field."
        if not duplicates
        else f"{len(duplicates)} repeated word{'s' if len(duplicates) != 1 else ''}: " + ", ".join(words) + ".",
        "Remove repeated words (see the waste check) and use the space for new keywords.",
    )

    _screenshot_item(builder, primary, secondary, screenshot_hits)

    parts = [
        ("App name", lengths.get("title", 0), APP_STORE_NAME_GOOD_CHARS, 30),
        ("Subtitle", lengths.get("subtitle", 0), APP_STORE_SUBTITLE_GOOD_CHARS, 30),
    ]
    _length_item(builder, "nameSubtitleUse", "App name and subtitle length", 10, parts)


def _screenshot_item(
    builder: _Builder,
    primary: TargetStat | None,
    secondary: Sequence[TargetStat],
    hits: Mapping[str, Sequence[int]] | None,
) -> None:
    """App Store: keywords in the captions of screenshots 1-3 (plan section 22.5). Checked only with captions."""
    label, max_points = "Keywords in screenshots 1-3", SCREENSHOT_ITEM_POINTS
    if hits is None:
        builder.not_checked(
            "screenshotKeywords",
            label,
            max_points,
            "Add your screenshot text (App Screenshot Text Extractor) to check this.",
            None,
        )
        return
    if primary is None:
        _no_target(builder, "screenshotKeywords", label, max_points)
        return
    kw = primary.keyword
    fix = (
        f'Put "{kw}" in the caption of one of the first {FIRST_SCREENSHOTS} screenshots: most visitors see only those.'
    )
    main_hits = list(hits.get(kw, ()))
    early = [index for index in main_hits if index <= FIRST_SCREENSHOTS]
    if early:
        builder.add(
            "screenshotKeywords",
            label,
            max_points,
            max_points,
            f'"{kw}" is in the caption of screenshot {early[0]}.',
            None,
        )
        return
    secondary_early = [t.keyword for t in secondary if any(i <= FIRST_SCREENSHOTS for i in hits.get(t.keyword, ()))]
    if main_hits or secondary_early:
        message = (
            f'"{kw}" appears only from screenshot {main_hits[0]} on.'
            if main_hits
            else f'Screenshots 1-{FIRST_SCREENSHOTS} have "{secondary_early[0]}" but not the main keyword.'
        )
        builder.add("screenshotKeywords", label, max_points, max_points * PARTIAL_SCREENSHOT_SHARE, message, fix)
        return
    builder.add("screenshotKeywords", label, max_points, 0, "No target keyword in the first screenshot captions.", fix)


def score_listing(
    store: Store,
    fields: Sequence[FieldStat],
    targets: Sequence[TargetStat],
    warnings: Sequence[DensityWarning],
    *,
    waste: WasteCheck | None = None,
    screenshot_hits: Mapping[str, Sequence[int]] | None = None,
) -> AsoScore:
    """The ASO Text Score of one listing from the analysis results (no text is read again).

    screenshot_hits: target keyword -> 1-based screenshots whose caption holds it; None when no captions were sent.
    """
    lengths = {item.field: item.length for item in fields}
    words = {item.field: item.words for item in fields}
    primary = targets[0] if targets else None
    secondary = list(targets[1:])
    builder = _Builder()
    if store == "play":
        stuffing = any(warning.code == "KEYWORD_STUFFING" for warning in warnings)
        _play(builder, lengths, words, primary, secondary, stuffing)
    else:
        _app_store(builder, lengths, primary, secondary, waste, lengths.get(KEYWORD_FIELD, 0) > 0, screenshot_hits)
    return builder.result(primary.keyword if primary else None)
