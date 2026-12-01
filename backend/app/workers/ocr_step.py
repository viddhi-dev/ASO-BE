"""One screenshot through preprocess, OCR, clean-up and layout. Blocking and CPU-bound: run it in a thread."""

from PIL import Image

from app.ocr.clean import clean_lines
from app.ocr.engine import OCREngine
from app.ocr.languages import is_rtl
from app.ocr.layout import ScreenshotText, split_layout
from app.ocr.preprocess import clamp_boxes, prepare_for_ocr


def read_screenshot(engine: OCREngine, image: Image.Image, language: str, brand: str | None = None) -> ScreenshotText:
    """brand: the app's brand words (layout.brand_words) for an app source, so its logo is never the caption."""
    raw = engine.read(prepare_for_ocr(image))
    lines = clean_lines(clamp_boxes(raw, image.size), language)
    return split_layout(lines, image.width, image.height, rtl=is_rtl(language), brand=brand)
