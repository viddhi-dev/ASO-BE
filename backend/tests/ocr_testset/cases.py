"""Synthetic OCR test cases: loads and validates expected.json (the text and style of every image)."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

TESTSET_DIR = Path(__file__).resolve().parent
EXPECTED_PATH = TESTSET_DIR / "expected.json"

type Background = Literal["solid", "gradient", "photo"]
type Theme = Literal["light", "dark"]
type Align = Literal["center", "left"]
type CaptionPosition = Literal["top", "bottom", "none"]

BACKGROUNDS: frozenset[str] = frozenset({"solid", "gradient", "photo"})
THEMES: frozenset[str] = frozenset({"light", "dark"})
ALIGNS: frozenset[str] = frozenset({"center", "left"})
CAPTION_POSITIONS: frozenset[str] = frozenset({"top", "bottom", "none"})
# Store screenshot sizes the set must cover: iPhone 6.9"/6.7", iPhone 6.5", iPad 12.9", Android, landscape.
SIZES: frozenset[tuple[int, int]] = frozenset({(1290, 2796), (1242, 2688), (2048, 2732), (1080, 1920), (2796, 1290)})
HEADLINE_PX_RANGE = (80, 140)
SUBHEADLINE_PX_RANGE = (40, 60)
MAX_HEADLINE_LINES = 2
UI_VALUE_SEPARATOR = "|"  # "Label|Value" draws the label on the left and the value on the right of one UI row


@dataclass(frozen=True, slots=True)
class Case:
    """One synthetic screenshot: the text it must show and how it is drawn."""

    id: str
    language: str
    width: int
    height: int
    background: Background
    theme: Theme
    align: Align
    caption: CaptionPosition
    headline_font: str
    body_font: str
    ui_font: str
    headline_px: int
    subheadline_px: int
    ui_px: int
    headline_lines: tuple[str, ...]
    subheadline: str
    ui: tuple[str, ...]
    accent_word: str | None

    @property
    def headline(self) -> str:
        """The expected headline: its lines joined by one space."""
        return " ".join(self.headline_lines)

    @property
    def caption_text(self) -> str:
        """Headline + subheadline, the text the keyword table is built from."""
        return f"{self.headline} {self.subheadline}".strip()

    @property
    def ui_strings(self) -> tuple[str, ...]:
        """Every UI string as drawn (a "Label|Value" row is two strings)."""
        return tuple(part for row in self.ui for part in row.split(UI_VALUE_SEPARATOR) if part)

    @property
    def is_landscape(self) -> bool:
        return self.width > self.height

    @property
    def is_tablet(self) -> bool:
        return not self.is_landscape and self.width / self.height > 0.7


def _require(condition: bool, case_id: str, message: str) -> None:
    if not condition:
        raise ValueError(f"expected.json case {case_id!r}: {message}")


def _case_from_dict(raw: dict[str, object]) -> Case:
    case_id = str(raw["id"])
    size = cast(list[int], raw["size"])
    headline_lines = tuple(cast(list[str], raw["headline"]))
    subheadline = str(raw.get("subheadline", ""))
    caption = str(raw["caption"])
    case = Case(
        id=case_id,
        language=str(raw["language"]),
        width=int(size[0]),
        height=int(size[1]),
        background=cast(Background, raw["background"]),
        theme=cast(Theme, raw["theme"]),
        align=cast(Align, raw["align"]),
        caption=cast(CaptionPosition, caption),
        headline_font=str(raw["headlineFont"]),
        body_font=str(raw["bodyFont"]),
        ui_font=str(raw["uiFont"]),
        headline_px=int(cast(int, raw.get("headlinePx", HEADLINE_PX_RANGE[0]))),
        subheadline_px=int(cast(int, raw.get("subheadlinePx", SUBHEADLINE_PX_RANGE[0]))),
        ui_px=int(cast(int, raw["uiPx"])),
        headline_lines=headline_lines,
        subheadline=subheadline,
        ui=tuple(cast(list[str], raw["ui"])),
        accent_word=cast(str | None, raw.get("accentWord")),
    )
    _require((case.width, case.height) in SIZES, case_id, f"size {size} is not a store screenshot size")
    _require(case.background in BACKGROUNDS, case_id, f"unknown background {case.background!r}")
    _require(case.theme in THEMES, case_id, f"unknown theme {case.theme!r}")
    _require(case.align in ALIGNS, case_id, f"unknown align {case.align!r}")
    _require(case.caption in CAPTION_POSITIONS, case_id, f"unknown caption position {caption!r}")
    _require(len(headline_lines) <= MAX_HEADLINE_LINES, case_id, "a headline has at most 2 lines")
    _require((caption == "none") == (not headline_lines and not subheadline), case_id, "caption 'none' iff no text")
    if headline_lines:
        low, high = HEADLINE_PX_RANGE
        _require(low <= case.headline_px <= high, case_id, f"headlinePx must be {low}..{high}")
    if subheadline:
        low, high = SUBHEADLINE_PX_RANGE
        _require(low <= case.subheadline_px <= high, case_id, f"subheadlinePx must be {low}..{high}")
    for font in (case.headline_font, case.body_font, case.ui_font):
        _require((TESTSET_DIR / "fonts" / font).is_file(), case_id, f"font {font!r} is not in fonts/")
    return case


def load_cases(path: Path = EXPECTED_PATH) -> list[Case]:
    """Read and validate every case; ids must be unique."""
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = [_case_from_dict(raw) for raw in data["cases"]]
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("expected.json: case ids must be unique")
    return cases
