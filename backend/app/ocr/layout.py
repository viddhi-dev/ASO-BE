"""Screenshot layout: merge word groups into rows and rows into blocks, then pick the headline, the subheadline
and the UI text. Pure. Every threshold lives in app/ocr/thresholds.py (measured in the Phase 2 OCR spike).

Store screenshots put a caption in large type above or below the device frame. Logos, badges ("4,8", "%"), big
in-app numbers and one-word app names are often as large as the caption, so the headline is the best-scoring
block (font size x sqrt(letters), lower in the middle band of the image), not simply the tallest text. The
subheadline is the smaller, aligned block right below it (or else right above it). Everything else is UI text.
When the app is known (app source), rows that are only its brand name are logos and never caption text.

Font size is estimated from the advance per character, not the box height (see thresholds.py). Arabic is the
exception: joined glyphs make the advance per character vary 0.59x inside one line, so Arabic rows are compared
by box height.
"""

import itertools
import math
import statistics
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from app.ocr.engine import OcrLine
from app.ocr.thresholds import (
    ALIGN_CENTRE_TOLERANCE,
    ALIGN_EDGE_TOLERANCE,
    BLOCK_MAX_GAP_HEIGHTS,
    BLOCK_MIN_SIZE_RATIO,
    BOX_PADDING_PER_HEIGHT,
    BRAND_FUZZY_MIN_CHARS,
    HEADLINE_LETTERS_CAP,
    HEADLINE_MIN_ALNUM,
    HEADLINE_MIN_SIZE_RATIO,
    LIST_ITEM_MAX_GAP_RATIO,
    MAX_OVERLAP_DEDUPE_CHARS,
    MIDDLE_BAND,
    MIDDLE_BAND_PENALTY,
    OVERLAP_CHARS_PER_DUPLICATE,
    PHONE_ASPECT_RATIO,
    ROW_MAX_GAP_HEIGHTS,
    ROW_MIN_SIZE_RATIO,
    ROW_MIN_VERTICAL_OVERLAP,
    SHORT_ROW_MAX_CENTRE_OFFSET,
    SHORT_ROW_MAX_CHARS,
    SHORT_ROW_MIN_HEIGHT_RATIO,
    SHORT_ROW_SIZE_PER_HEIGHT,
    SPACED_LIST_MIN_GAP_HEIGHTS,
    SPACED_LIST_MIN_ROWS,
    STRAY_MAX_HEIGHT_RATIO,
    SUBHEADLINE_MAX_GAP_ABOVE_HEIGHTS,
    SUBHEADLINE_MAX_GAP_BELOW_HEIGHTS,
    SUBHEADLINE_MAX_SIZE_RATIO,
    SUBHEADLINE_MIN_SIZE_RATIO,
    SUBHEADLINE_MIN_SIZE_SHORT_SIDE_RATIO,
)

type LineRole = Literal["headline", "subheadline", "ui"]

CONFIDENCE_DECIMALS = 3
_EN_DASH, _EM_DASH = chr(0x2013), chr(0x2014)
# Store titles put the brand first: "Revolut - Banking & Beyond", "Duolingo: Learn Languages".
BRAND_SEPARATORS = (":", " - ", f" {_EN_DASH} ", f" {_EM_DASH} ", ",", "|")


@dataclass(frozen=True, slots=True)
class LayoutLine:
    text: str
    confidence: float
    box: tuple[int, int, int, int]
    role: LineRole


@dataclass(frozen=True, slots=True)
class ScreenshotText:
    headline: str
    subheadline: str
    caption: str
    ui_text: list[str]
    lines: list[LayoutLine]  # one per text row, reading order
    confidence: float | None  # mean confidence of the caption lines; None without a caption


@dataclass(slots=True)
class _Row:
    """One visual text row: one or more engine boxes side by side."""

    x: int
    y: int
    w: int
    h: int
    text: str
    confidence: float
    weight: int = field(init=False)  # characters behind `confidence`, for the length-weighted mean

    def __post_init__(self) -> None:
        self.weight = max(1, len(self.text))

    @property
    def chars(self) -> int:
        return sum(1 for c in self.text if not c.isspace() and not unicodedata.category(c).startswith("M"))

    @property
    def alnum(self) -> int:
        return sum(1 for c in self.text if c.isalnum())

    @property
    def short(self) -> bool:
        return self.chars <= SHORT_ROW_MAX_CHARS

    @property
    def cursive(self) -> bool:
        """Mostly Arabic letters: only the box height tracks the font size."""
        letters = [c for c in self.text if c.isalpha()]
        arabic = sum(1 for c in letters if unicodedata.name(c, "").startswith("ARABIC"))
        return bool(letters) and arabic * 2 > len(letters)

    @property
    def size(self) -> float:
        """Font-size proxy in pixels: advance per visible character, box padding removed."""
        if self.short or self.cursive:
            return self.h * SHORT_ROW_SIZE_PER_HEIGHT
        return max(self.w - BOX_PADDING_PER_HEIGHT * self.h, 1) / self.chars


type _Block = list[_Row]


def _ratio(a: float, b: float) -> float:
    return min(a, b) / max(a, b, 1e-6)


def _similar(row: _Row, others: Sequence[_Row], minimum: float) -> bool:
    """Same font size? Char width for normal rows, box height for Arabic rows and when either side is short."""
    if row.cursive or any(other.cursive for other in others):
        return _ratio(row.h, statistics.median(other.h for other in others)) >= minimum
    if row.short or all(other.short for other in others):
        return _ratio(row.h, statistics.median(other.h for other in others)) >= SHORT_ROW_MIN_HEIGHT_RATIO
    return _ratio(row.size, statistics.median(other.size for other in others if not other.short)) >= minimum


def _join(left: str, right: str, overlap_chars: float) -> str:
    """Joins two word groups; drops letters both boxes read where the boxes overlap by at least that many letters."""
    for n in range(MAX_OVERLAP_DEDUPE_CHARS, 0, -1):
        if (
            overlap_chars >= OVERLAP_CHARS_PER_DUPLICATE * n
            and len(left) > n
            and left[-n:].casefold() == right[:n].casefold()
        ):
            return f"{left} {right[n:].lstrip()}".strip()
    return f"{left} {right}"


def _vertical_overlap(a: _Row, b: _Row) -> float:
    top, bottom = max(a.y, b.y), min(a.y + a.h, b.y + b.h)
    return max(0, bottom - top) / max(min(a.h, b.h), 1)


def _centred(a: _Row, b: _Row) -> bool:
    """Short rows only: vertical centres close enough to be one text line, not an icon hanging below it."""
    if not (a.short or b.short):
        return True
    return abs((a.y + a.h / 2) - (b.y + b.h / 2)) <= SHORT_ROW_MAX_CENTRE_OFFSET * max(a.h, b.h)


def _stray(row: _Row, inside: _Row) -> bool:
    """A tiny short detection inside another row's height: a misread icon or stroke, never caption text."""
    return (
        row.short
        and row.h <= STRAY_MAX_HEIGHT_RATIO * inside.h
        and max(0, min(row.y + row.h, inside.y + inside.h) - max(row.y, inside.y)) >= row.h / 2
    )


def _absorb(target: _Row, row: _Row, rtl: bool) -> None:
    gap = row.x - (target.x + target.w)
    overlap_chars = max(0, -gap) / max(min(row.size, target.size), 1)
    # Direction per row, not per job: Gulf storefronts often show English captions in an Arabic job.
    right_to_left = rtl and (row.cursive or target.cursive)
    target.text = (
        _join(row.text, target.text, overlap_chars) if right_to_left else _join(target.text, row.text, overlap_chars)
    )
    total = target.weight + row.weight
    target.confidence = (target.confidence * target.weight + row.confidence * row.weight) / total
    target.weight = total
    right, bottom = max(target.x + target.w, row.x + row.w), max(target.y + target.h, row.y + row.h)
    target.x, target.y = min(target.x, row.x), min(target.y, row.y)
    target.w, target.h = right - target.x, bottom - target.y


def _rows(lines: Sequence[OcrLine], rtl: bool) -> list[_Row]:
    """Merges boxes that sit on one text row; words left to right (right to left for Arabic rows of an RTL
    language). Reading order."""
    rows = [_Row(*line.box, line.text.strip(), line.confidence) for line in lines if line.text.strip()]
    merged: list[_Row] = []
    for row in sorted(rows, key=lambda r: r.x):
        for target in merged:
            gap = row.x - (target.x + target.w)
            if (
                _vertical_overlap(row, target) >= ROW_MIN_VERTICAL_OVERLAP
                and _centred(row, target)
                and _similar(row, [target], ROW_MIN_SIZE_RATIO)
                and gap <= ROW_MAX_GAP_HEIGHTS * max(row.h, target.h)
            ):
                _absorb(target, row, rtl)
                break
        else:
            merged.append(row)
    merged.sort(key=lambda row: (row.y, row.x))
    return merged


def _blocks(rows: list[_Row]) -> list[_Block]:
    """Groups consecutive rows of the same size into paragraphs. Rows without a letter or digit ("*****", "•")
    and stray specks inside the previous row are left out, so they never split a caption."""
    blocks: list[_Block] = []
    for row in rows:
        if row.alnum == 0 or (blocks and _stray(row, blocks[-1][-1])):
            continue
        if blocks:
            last = blocks[-1][-1]
            gap = row.y - (last.y + last.h)
            overlap_x = min(row.x + row.w, last.x + last.w) - max(row.x, last.x) > 0
            left, right = min(r.x for r in blocks[-1]), max(r.x + r.w for r in blocks[-1])
            # A short row ("50%", "to") joins only below the block's text column, not off its edge (an icon "8").
            in_column = not row.short or left <= row.x + row.w / 2 <= right
            if (
                overlap_x
                and in_column
                and _similar(row, blocks[-1], BLOCK_MIN_SIZE_RATIO)
                and gap <= BLOCK_MAX_GAP_HEIGHTS * max(row.h, last.h)
            ):
                blocks[-1].append(row)
                continue
        blocks.append([row])
    return blocks


def _size(block: _Block) -> float:
    sized = [row.size for row in block if not row.short] or [row.size for row in block]
    return statistics.median(sized)


def _text(block: _Block) -> str:
    return " ".join(row.text for row in block)


def _gap(upper: _Block, lower: _Block) -> int:
    return lower[0].y - (upper[-1].y + upper[-1].h)


def _tokens(text: str) -> set[str]:
    return {token for token in "".join(c if c.isalnum() else " " for c in text.casefold()).split() if len(token) > 1}


def brand_name(app_title: str) -> str:
    """The brand part of a store title: "Revolut - Banking & Beyond" -> "Revolut". The rest is often a keyword
    phrase that captions repeat, so only the brand may be treated as a logo."""
    cut = len(app_title)
    for separator in BRAND_SEPARATORS:
        found = app_title.find(separator)
        if found > 0:
            cut = min(cut, found)
    return app_title[:cut].strip()


def brand_words(app_title: str, package: str | None = None) -> str:
    """Brand words for split_layout: the brand part of the title, plus the Play package name when there is one."""
    return f"{brand_name(app_title)} {package or ''}".strip()


def _one_edit_apart(a: str, b: str) -> bool:
    """At most one substitution, insertion or deletion: a stylised wordmark misread by one letter ("ifeod")."""
    if abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return a[i + 1 :] == b[i + 1 :] or a[i:] == b[i + 1 :] or a[i + 1 :] == b[i:]


def _brand_token(token: str, brand_tokens: set[str]) -> bool:
    if token in brand_tokens:
        return True
    return len(token) >= BRAND_FUZZY_MIN_CHARS and any(_one_edit_apart(token, brand) for brand in brand_tokens)


def _is_brand(row: _Row, brand_tokens: set[str]) -> bool:
    """A row that is only the app's brand name (a logo or wordmark), ignoring one-letter icon misreads."""
    tokens = _tokens(row.text)
    return bool(brand_tokens) and bool(tokens) and all(_brand_token(token, brand_tokens) for token in tokens)


def _trim_brand(block: _Block, brand_tokens: set[str]) -> _Block:
    """Drops one-word logo rows at the top of a block: a wordmark in the caption's font size joins the block.

    Only leading one-word rows: a caption may itself start with a two-word brand ("Яндекс Музыка и другие ...")
    or end with it ("... con Satispay!")."""
    start = 0
    while start < len(block) and len(_tokens(block[start].text)) == 1 and _is_brand(block[start], brand_tokens):
        start += 1
    return block[start:]


def _score(block: _Block, height: int) -> float:
    letters = sum(row.alnum for row in block)
    centre = (block[0].y + block[-1].y + block[-1].h) / 2 / height
    in_middle = MIDDLE_BAND[0] < centre < MIDDLE_BAND[1]
    return _size(block) * math.sqrt(min(letters, HEADLINE_LETTERS_CAP)) * (MIDDLE_BAND_PENALTY if in_middle else 1)


def _aligned(a: _Block, b: _Block, width: int) -> bool:
    """Same alignment axis: centred on the same x, or sharing the left or right edge."""
    a_left, a_right = min(r.x for r in a), max(r.x + r.w for r in a)
    b_left, b_right = min(r.x for r in b), max(r.x + r.w for r in b)
    return (
        abs((a_left + a_right) - (b_left + b_right)) / 2 <= ALIGN_CENTRE_TOLERANCE * width
        or abs(a_left - b_left) <= ALIGN_EDGE_TOLERANCE * width
        or abs(a_right - b_right) <= ALIGN_EDGE_TOLERANCE * width
    )


def _x_overlap(a: _Block, b: _Block) -> bool:
    return min(max(r.x + r.w for r in a), max(r.x + r.w for r in b)) > max(min(r.x for r in a), min(r.x for r in b))


def _subheadline(blocks: list[_Block], headline: _Block, width: int, reference: float) -> _Block:
    # Blocks of 1-3 character rows (an icon "8", a badge "%") are never a subheadline and are looked past, and so
    # are blocks beside the headline's column: in a landscape screenshot the device's UI rows sit between the
    # headline and its subheadline in y.
    worded = [
        block
        for block in blocks
        if block is headline or (not all(row.short for row in block) and _x_overlap(block, headline))
    ]
    position = next(index for index, block in enumerate(worded) if block is headline)
    head_h = statistics.median(row.h for row in headline)
    # Below first: most captions put the subheadline under the headline; a lead-in line above sits closer.
    for index, max_gap in (
        (position + 1, SUBHEADLINE_MAX_GAP_BELOW_HEIGHTS),
        (position - 1, SUBHEADLINE_MAX_GAP_ABOVE_HEIGHTS),
    ):
        if not 0 <= index < len(worded):
            continue
        neighbour = worded[index]
        ratio = _size(neighbour) / _size(headline)
        gap = _gap(headline, neighbour) if index > position else _gap(neighbour, headline)
        if (
            SUBHEADLINE_MIN_SIZE_RATIO <= ratio < SUBHEADLINE_MAX_SIZE_RATIO
            and _size(neighbour) >= SUBHEADLINE_MIN_SIZE_SHORT_SIDE_RATIO * reference
            and gap <= max_gap * head_h
            and _aligned(neighbour, headline, width)
            and not (index < position and _list_item(worded, index, gap, width))
        ):
            return neighbour
    return []


def _list_item(blocks: list[_Block], index: int, gap_to_headline: int, width: int) -> bool:
    """The block at index (above the headline) continues an evenly spaced list of same-size rows above it."""
    if index == 0:
        return False
    block, above = blocks[index], blocks[index - 1]
    return (
        _ratio(_size(block), _size(above)) >= BLOCK_MIN_SIZE_RATIO
        and _aligned(block, above, width)
        and _gap(above, block) <= LIST_ITEM_MAX_GAP_RATIO * max(gap_to_headline, 0)
    )


def _spaced_list(block: _Block) -> bool:
    """Rows set well apart (see SPACED_LIST_MIN_GAP_HEIGHTS): a list of logos or menu items, not one caption."""
    if len(block) < SPACED_LIST_MIN_ROWS:
        return False
    gaps = [lower.y - (upper.y + upper.h) for upper, lower in itertools.pairwise(block)]
    return statistics.median(gaps) > SPACED_LIST_MIN_GAP_HEIGHTS * statistics.median(row.h for row in block)


def reference_side(width: int, height: int) -> float:
    """The side the size floors are relative to (see PHONE_ASPECT_RATIO): the short side of a phone screenshot,
    the long side / 1.78 of a squarer (iPad, tablet) one."""
    return min(width, height, max(width, height) / PHONE_ASPECT_RATIO)


def _caption(rows: list[_Row], width: int, height: int, brand: str | None) -> tuple[_Block, _Block]:
    """The headline and subheadline rows (either may be empty)."""
    reference = reference_side(width, height)
    brand_tokens = _tokens(brand or "")
    blocks = [trimmed for block in _blocks(rows) if (trimmed := _trim_brand(block, brand_tokens))]
    candidates = [
        block
        for block in blocks
        if _size(block) >= HEADLINE_MIN_SIZE_RATIO * reference
        and sum(row.alnum for row in block) >= HEADLINE_MIN_ALNUM
        and not _spaced_list(block)
    ]
    if not candidates:
        return [], []
    headline = max(candidates, key=lambda block: _score(block, height))
    return headline, _subheadline(blocks, headline, width, reference)


def split_layout(
    lines: Sequence[OcrLine], width: int, height: int, *, rtl: bool = False, brand: str | None = None
) -> ScreenshotText:
    """Headline, subheadline and UI text of one screenshot's cleaned OCR lines.

    rtl: the language is written right to left (words of a row join in that order). brand: the app's brand words
    when known (brand_words()), so its logo never becomes the caption.
    """
    rows = _rows(lines, rtl)
    headline, subheadline = _caption(rows, width, height, brand)
    roles: dict[int, LineRole] = {id(row): "headline" for row in headline}
    roles.update({id(row): "subheadline" for row in subheadline})
    layout = [
        LayoutLine(
            row.text, round(row.confidence, CONFIDENCE_DECIMALS), (row.x, row.y, row.w, row.h), roles.get(id(row), "ui")
        )
        for row in rows
    ]
    caption_confidences = [row.confidence for row in rows if id(row) in roles]
    headline_text, subheadline_text = _text(headline), _text(subheadline)
    return ScreenshotText(
        headline=headline_text,
        subheadline=subheadline_text,
        caption=f"{headline_text} {subheadline_text}".strip(),
        ui_text=[line.text for line in layout if line.role == "ui"],
        lines=layout,
        confidence=round(statistics.fmean(caption_confidences), CONFIDENCE_DECIMALS) if caption_confidences else None,
    )
