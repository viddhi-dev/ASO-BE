"""Deterministic stand-in OCR engine (OCR_ENGINE=fake): plausible screenshot text without any model.

The same image always gives the same lines: the caption is picked from a fixed list by a hash of a small
thumbnail, and every box is placed relative to the image size like a real store screenshot (big headline
near the top, a smaller subheadline, tiny UI text below). A blank image (one flat color) reads as no text,
so the "no caption text" path can be tried by hand.
"""

import hashlib

from PIL import Image

from app.ocr.engine import OcrLine

# (headline lines, subheadline, UI texts)
FAKE_CAPTIONS: tuple[tuple[tuple[str, ...], str, tuple[str, ...]], ...] = (
    (("Sleep better", "every night"), "Relaxing sleep sounds and stories", ("Tonight", "Rain on leaves", "12 min")),
    (("Meditate in", "just 10 minutes"), "Guided meditation for stress relief", ("Daily Calm", "Start", "Day 4")),
    (("Track your habits",), "Build a morning routine that lasts", ("Mon", "Tue", "Wed", "Streak 7 days")),
    (("Focus music",), "Stay in the zone with focus sounds", ("Deep work", "25:00", "Play")),
)
_THUMBNAIL_PX = 16
# A flat image (max - min of the grey values below this) holds no text.
_BLANK_CONTRAST = 8

# Line geometry as shares of the image height (headline, subheadline, UI text) and their confidences.
_HEADLINE_TOP = 0.06
_HEADLINE_HEIGHT = 0.045
_SUBHEADLINE_HEIGHT = 0.02
_UI_TOP = 0.45
_UI_HEIGHT = 0.012
_LINE_GAP = 0.012
_HEADLINE_CONFIDENCE = (0.981, 0.957)
_SUBHEADLINE_CONFIDENCE = 0.934
_UI_CONFIDENCE = (0.912, 0.873, 0.701, 0.655)
# One line below the clean-up threshold (app/ocr/thresholds.py), as real engines return noise too.
_NOISE = ("|||", 0.31)
# Average glyph width relative to the line height, for a plausible box width.
_CHAR_WIDTH_RATIO = 0.55


def _pick(image: Image.Image) -> int | None:
    grey = image.convert("L").resize((_THUMBNAIL_PX, _THUMBNAIL_PX))
    low, high = grey.getextrema()
    if high - low < _BLANK_CONTRAST:
        return None
    digest = hashlib.sha256(grey.tobytes()).digest()
    return digest[0] % len(FAKE_CAPTIONS)


def _line(text: str, confidence: float, top: float, height: float, image: Image.Image) -> OcrLine:
    h = max(1, round(height * image.height))
    w = min(image.width, max(1, round(len(text) * h * _CHAR_WIDTH_RATIO)))
    x = max(0, (image.width - w) // 2)
    return OcrLine(text, confidence, (x, round(top * image.height), w, h))


class FakeOcrEngine:
    name = "fake"

    def read(self, image: Image.Image) -> list[OcrLine]:
        choice = _pick(image)
        if choice is None:
            return []
        headline, subheadline, ui_texts = FAKE_CAPTIONS[choice]
        lines: list[OcrLine] = []
        top = _HEADLINE_TOP
        for index, text in enumerate(headline):
            confidence = _HEADLINE_CONFIDENCE[index % len(_HEADLINE_CONFIDENCE)]
            lines.append(_line(text, confidence, top, _HEADLINE_HEIGHT, image))
            top += _HEADLINE_HEIGHT + _LINE_GAP
        lines.append(_line(subheadline, _SUBHEADLINE_CONFIDENCE, top + _LINE_GAP, _SUBHEADLINE_HEIGHT, image))
        top = _UI_TOP
        for index, text in enumerate(ui_texts):
            lines.append(_line(text, _UI_CONFIDENCE[index % len(_UI_CONFIDENCE)], top, _UI_HEIGHT, image))
            top += _UI_HEIGHT * 3
        lines.append(_line(_NOISE[0], _NOISE[1], top, _UI_HEIGHT, image))
        return lines
