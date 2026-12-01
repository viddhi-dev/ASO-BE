"""Draws one synthetic store screenshot: background, caption band and a fake device frame with UI text."""

import random
import zlib
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

from tests.ocr_testset.cases import TESTSET_DIR, UI_VALUE_SEPARATOR, Case

FONTS_DIR = TESTSET_DIR / "fonts"
COMPLEX_SCRIPT_LANGUAGES = frozenset({"ar", "hi"})  # need libraqm (HarfBuzz + FriBiDi) to shape correctly
RTL_LANGUAGES = frozenset({"ar"})
STATUS_BAR_FONT = "NotoSans-Bold.ttf"  # the "9:41" clock is drawn in a Latin font for every language

NOISE_TILE_PX = 256
NOISE_BLEND = 0.10
PHOTO_GRID = (6, 12)  # coarse colour grid that is upscaled into soft "photo" blobs
PHOTO_OVERLAY_ALPHA = 0.38  # designers darken/lighten a photo behind the caption; keeps contrast realistic
HEADLINE_LINE_PITCH = 1.12
SUBHEADLINE_LINE_PITCH = 1.25
HEADLINE_TO_SUB_GAP = 0.45  # x headline px
SIDE_MARGIN_RATIO = 0.07
CAPTION_PAD_RATIO = 0.055  # x canvas height, above (top caption) or below (bottom caption) the text
FRAME_GAP_RATIO = 0.035
MIN_SHRINK_PX = 2

type Role = Literal["headline", "subheadline", "ui"]
type Rgb = tuple[int, int, int]

LIGHT_BACKGROUNDS: tuple[Rgb, ...] = (
    (246, 241, 233),
    (232, 244, 253),
    (255, 236, 229),
    (237, 247, 237),
    (243, 238, 255),
)
DARK_BACKGROUNDS: tuple[Rgb, ...] = ((17, 24, 39), (12, 18, 46), (30, 10, 50), (5, 46, 22), (40, 12, 20))
LIGHT_TEXT: tuple[Rgb, ...] = ((17, 24, 39), (31, 41, 55), (12, 35, 64), (40, 20, 10))
DARK_TEXT: tuple[Rgb, ...] = ((255, 255, 255), (248, 250, 252), (255, 247, 230))
LIGHT_ACCENTS: tuple[Rgb, ...] = ((37, 99, 235), (220, 38, 38), (5, 150, 105), (124, 58, 237))
DARK_ACCENTS: tuple[Rgb, ...] = ((250, 204, 21), (52, 211, 153), (96, 165, 250), (251, 146, 60))
UI_LIGHT = ((250, 250, 252), (17, 24, 39), (233, 236, 242))  # screen, text, card
UI_DARK = ((24, 24, 28), (240, 240, 245), (44, 44, 52))
BEZEL: Rgb = (22, 22, 24)
BEZEL_EDGE: Rgb = (92, 92, 98)


@dataclass(frozen=True, slots=True)
class DrawnLine:
    role: Role
    text: str
    box: tuple[int, int, int, int]  # x, y, w, h of the drawn glyphs, in canvas pixels
    font_px: int


@dataclass(slots=True)
class Rendered:
    image: Image.Image
    headline_px: int  # after shrinking a too-wide headline to fit
    frame: tuple[int, int, int, int]
    lines: list[DrawnLine] = field(default_factory=list)


def raqm_available() -> bool:
    """True when Pillow can shape Arabic and Devanagari (libraqm + FriBiDi found at run time)."""
    return bool(features.check("raqm"))


def needs_raqm(case: Case) -> bool:
    return case.language in COMPLEX_SCRIPT_LANGUAGES


@cache
def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    engine = ImageFont.Layout.RAQM if raqm_available() else ImageFont.Layout.BASIC
    return ImageFont.truetype(str(FONTS_DIR / name), size, layout_engine=engine)


def _seed(case_id: str) -> int:
    return zlib.crc32(case_id.encode("utf-8"))


def _mix(a: Rgb, b: Rgb, t: float) -> Rgb:
    return (round(a[0] + (b[0] - a[0]) * t), round(a[1] + (b[1] - a[1]) * t), round(a[2] + (b[2] - a[2]) * t))


def _jitter(color: Rgb, rng: random.Random, amount: int) -> Rgb:
    r, g, b = (max(0, min(255, c + rng.randint(-amount, amount))) for c in color)
    return (r, g, b)


def _noise_tile(rng: random.Random) -> Image.Image:
    # Pillow's effect_noise uses C rand(), which is not seeded per image, so the noise comes from our rng.
    tile = Image.frombytes("L", (NOISE_TILE_PX, NOISE_TILE_PX), rng.randbytes(NOISE_TILE_PX * NOISE_TILE_PX))
    return Image.merge("RGB", (tile, tile, tile))


def _tiled(tile: Image.Image, size: tuple[int, int]) -> Image.Image:
    out = Image.new("RGB", size)
    for y in range(0, size[1], tile.height):
        for x in range(0, size[0], tile.width):
            out.paste(tile, (x, y))
    return out


def _background(case: Case, rng: random.Random) -> Image.Image:
    size = (case.width, case.height)
    palette = LIGHT_BACKGROUNDS if case.theme == "light" else DARK_BACKGROUNDS
    base = rng.choice(palette)
    if case.background == "solid":
        return Image.new("RGB", size, base)
    if case.background == "gradient":
        other = _jitter(rng.choice(palette), rng, 30)
        mask = Image.linear_gradient("L") if rng.random() < 0.6 else Image.radial_gradient("L")
        return Image.composite(Image.new("RGB", size, other), Image.new("RGB", size, base), mask.resize(size))
    grid = Image.new("RGB", PHOTO_GRID)
    for y in range(PHOTO_GRID[1]):
        for x in range(PHOTO_GRID[0]):
            grid.putpixel((x, y), _jitter(base, rng, 90))
    photo = grid.resize(size, Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(case.width / 60))
    photo = Image.blend(photo, _tiled(_noise_tile(rng), size), NOISE_BLEND)
    return Image.blend(photo, Image.new("RGB", size, base), PHOTO_OVERLAY_ALPHA)


def _direction(case: Case) -> str | None:
    return "rtl" if case.language in RTL_LANGUAGES else None


def _text_kwargs(case: Case) -> dict[str, str]:
    if not raqm_available():
        return {}
    kwargs = {"language": case.language}
    direction = _direction(case)
    if direction:
        kwargs["direction"] = direction
    return kwargs


def _width(font: ImageFont.FreeTypeFont, text: str, case: Case) -> float:
    return font.getlength(text, **_text_kwargs(case))


def _wrap(text: str, font: ImageFont.FreeTypeFont, max_width: float, case: Case) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and _width(font, candidate, case) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _line_x(case: Case, line_width: float, left: int, right: int) -> int:
    if case.align == "center":
        return round(left + (right - left - line_width) / 2)
    if case.language in RTL_LANGUAGES:  # "left" means start-aligned, which is the right edge for RTL
        return round(right - line_width)
    return left


def _draw_text(
    draw: ImageDraw.ImageDraw,
    case: Case,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Rgb,
    accent: Rgb | None = None,
) -> tuple[int, int, int, int]:
    """Draws text with its top-left at xy (ascender line); returns the glyph box as x, y, w, h."""
    kwargs = _text_kwargs(case)
    if accent and case.accent_word and case.language not in COMPLEX_SCRIPT_LANGUAGES:
        start = 0
        for word in text.split(" "):
            offset = round(font.getlength(text[:start], **kwargs))
            colour = accent if word.strip(",.!?").casefold() == case.accent_word.casefold() else fill
            draw.text((xy[0] + offset, xy[1]), word, font=font, fill=colour, anchor="la", **kwargs)
            start += len(word) + 1
    else:
        draw.text(xy, text, font=font, fill=fill, anchor="la", **kwargs)
    left, top, right, bottom = draw.textbbox(xy, text, font=font, anchor="la", **kwargs)
    return (round(left), round(top), round(right - left), round(bottom - top))


def _fit_headline(case: Case, max_width: int) -> tuple[ImageFont.FreeTypeFont, int]:
    size = case.headline_px
    font = _font(case.headline_font, size)
    while size > MIN_SHRINK_PX * 10 and max(_width(font, line, case) for line in case.headline_lines) > max_width:
        size -= MIN_SHRINK_PX
        font = _font(case.headline_font, size)
    return font, size


def _caption_block(case: Case, width: int) -> tuple[list[tuple[Role, str, ImageFont.FreeTypeFont, int]], int, int]:
    """Lays out caption lines; returns (role, text, font, line pitch) per line, total height and headline px."""
    margin = round(width * SIDE_MARGIN_RATIO)
    max_width = width - 2 * margin
    block: list[tuple[Role, str, ImageFont.FreeTypeFont, int]] = []
    headline_px = 0
    if case.headline_lines:
        font, headline_px = _fit_headline(case, max_width)
        block.extend(("headline", line, font, round(headline_px * HEADLINE_LINE_PITCH)) for line in case.headline_lines)
    if case.subheadline:
        font = _font(case.body_font, case.subheadline_px)
        pitch = round(case.subheadline_px * SUBHEADLINE_LINE_PITCH)
        block.extend(("subheadline", line, font, pitch) for line in _wrap(case.subheadline, font, max_width, case))
    height = sum(pitch for _, _, _, pitch in block)
    if case.headline_lines and case.subheadline:
        height += round(headline_px * HEADLINE_TO_SUB_GAP)
    return block, height, headline_px


def _draw_caption(
    draw: ImageDraw.ImageDraw,
    case: Case,
    rng: random.Random,
    top: int,
    block: list[tuple[Role, str, ImageFont.FreeTypeFont, int]],
    headline_px: int,
) -> list[DrawnLine]:
    text_palette = LIGHT_TEXT if case.theme == "light" else DARK_TEXT
    accent_palette = LIGHT_ACCENTS if case.theme == "light" else DARK_ACCENTS
    fill = rng.choice(text_palette)
    background = (LIGHT_BACKGROUNDS if case.theme == "light" else DARK_BACKGROUNDS)[0]
    sub_fill = _mix(fill, background, 0.25)  # subheadlines are usually a little lighter than the headline
    accent = rng.choice(accent_palette)
    margin = round(case.width * SIDE_MARGIN_RATIO)
    drawn: list[DrawnLine] = []
    y = top
    previous_role: Role | None = None
    for role, text, font, pitch in block:
        if previous_role == "headline" and role == "subheadline":
            y += round(headline_px * HEADLINE_TO_SUB_GAP)
        x = _line_x(case, _width(font, text, case), margin, case.width - margin)
        colour = fill if role == "headline" else sub_fill
        box = _draw_text(draw, case, (x, y), text, font, colour, accent if role == "headline" else None)
        drawn.append(DrawnLine(role, text, box, int(font.size)))
        y += pitch
        previous_role = role
    return drawn


def _frame_rect(case: Case, caption_top: int, caption_height: int) -> tuple[int, int, int, int]:
    w, h = case.width, case.height
    gap = round(h * FRAME_GAP_RATIO)
    if case.is_landscape:
        frame_h = h - (caption_top + caption_height + gap) + round(h * 0.08)  # runs off the bottom edge
        frame_w = min(round(frame_h * 2.1), round(w * 0.72))
        return ((w - frame_w) // 2, caption_top + caption_height + gap, frame_w, frame_h)
    aspect = 1.33 if case.is_tablet else 2.05
    frame_w = round(w * (0.8 if case.is_tablet else 0.74))
    if case.caption == "bottom":
        frame_top = round(h * 0.04)
        frame_h = caption_top - gap - frame_top
        frame_w = min(frame_w, round(frame_h / aspect))
        return ((w - frame_w) // 2, frame_top, frame_w, frame_h)
    frame_top = caption_top + caption_height + gap if case.caption == "top" else round(h * 0.05)
    return ((w - frame_w) // 2, frame_top, frame_w, round(frame_w * aspect))


def _draw_frame(image: Image.Image, case: Case, rng: random.Random, rect: tuple[int, int, int, int]) -> list[DrawnLine]:
    draw = ImageDraw.Draw(image)
    x, y, w, h = rect
    bezel = round(w * (0.025 if case.is_tablet else 0.035))
    radius = round(min(w, h) * (0.05 if case.is_tablet else 0.13))
    draw.rounded_rectangle((x, y, x + w, y + h), radius=radius, fill=BEZEL, outline=BEZEL_EDGE, width=3)
    screen_bg, ui_text, card = UI_LIGHT if rng.random() < 0.55 else UI_DARK
    sx, sy, sw, sh = x + bezel, y + bezel, w - 2 * bezel, h - 2 * bezel
    draw.rounded_rectangle((sx, sy, sx + sw, sy + sh), radius=max(radius - bezel, 4), fill=screen_bg)
    if not case.is_tablet and not case.is_landscape:
        island_w = round(sw * 0.3)
        draw.rounded_rectangle(
            (sx + (sw - island_w) // 2, sy + round(sw * 0.03), sx + (sw + island_w) // 2, sy + round(sw * 0.1)),
            radius=round(sw * 0.035),
            fill=(0, 0, 0),
        )
    visible_bottom = min(case.height, sy + sh) - round(case.ui_px * 0.8)
    pad = round(sw * 0.07)
    drawn: list[DrawnLine] = []
    clock_font = _font(STATUS_BAR_FONT, round(case.ui_px * 0.9))
    title_font = _font(case.ui_font, round(case.ui_px * 1.45))
    row_font = _font(case.ui_font, case.ui_px)
    cursor = sy + round(sw * 0.045)
    accent = rng.choice(LIGHT_ACCENTS)
    for index, row in enumerate(case.ui):
        if index == 0:
            font, row_height, x0 = clock_font, round(case.ui_px * 2.4), sx + round(sw * 0.09)
        elif index == 1:
            font, row_height, x0 = title_font, round(case.ui_px * 2.6), sx + pad
        else:
            font, row_height, x0 = row_font, round(case.ui_px * 2.7), sx + pad
        line_height = int(font.size)
        if cursor + row_height > visible_bottom:
            raise ValueError(f"case {case.id!r}: UI row {row!r} does not fit in the visible frame")
        if index >= 2:
            draw.rounded_rectangle(
                (sx + pad // 2, cursor, sx + sw - pad // 2, cursor + round(case.ui_px * 2.2)),
                radius=round(case.ui_px * 0.5),
                fill=card,
            )
            dot = round(case.ui_px * 0.8)
            draw.ellipse(
                (x0, cursor + round(case.ui_px * 0.7), x0 + dot, cursor + round(case.ui_px * 0.7) + dot), fill=accent
            )
            x0 += round(dot * 1.6)
        text_y = cursor + (round(case.ui_px * 2.2) - line_height) // 2 if index >= 2 else cursor
        label, _, value = row.partition(UI_VALUE_SEPARATOR)
        rtl = case.language in RTL_LANGUAGES and index > 0
        label_x = sx + sw - pad - round(_width(font, label, case)) if rtl else x0
        drawn.append(
            DrawnLine("ui", label, _draw_text(draw, case, (label_x, text_y), label, font, ui_text), line_height)
        )
        if value:
            value_x = x0 if rtl else sx + sw - pad - round(_width(font, value, case))
            box = _draw_text(draw, case, (value_x, text_y), value, font, _mix(ui_text, screen_bg, 0.35))
            drawn.append(DrawnLine("ui", value, box, line_height))
        cursor += row_height
    return drawn


def render_case(case: Case) -> Rendered:
    """Draws the case deterministically (the seed comes from the case id)."""
    rng = random.Random(_seed(case.id))  # noqa: S311 -- deterministic test data, not security
    image = _background(case, rng)
    draw = ImageDraw.Draw(image)
    block, caption_height, headline_px = _caption_block(case, case.width)
    pad = round(case.height * CAPTION_PAD_RATIO)
    caption_top = case.height - pad - caption_height if case.caption == "bottom" else pad
    caption_lines = _draw_caption(draw, case, rng, caption_top, block, headline_px) if block else []
    frame = _frame_rect(case, caption_top, caption_height if block else 0)
    ui_lines = _draw_frame(image, case, rng, frame)
    return Rendered(image=image, headline_px=headline_px, frame=frame, lines=[*caption_lines, *ui_lines])


def save(rendered: Rendered, case: Case, out_dir: Path) -> Path:
    """PNG for flat designs, JPEG (quality 92, like the upload re-encode) for photo backgrounds."""
    if case.background == "photo":
        path = out_dir / f"{case.id}.jpg"
        rendered.image.save(path, "JPEG", quality=92)
    else:
        path = out_dir / f"{case.id}.png"
        rendered.image.save(path, "PNG", compress_level=1)
    return path
