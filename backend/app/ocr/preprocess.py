"""Image preparation before OCR, and keeping the engine's boxes inside the stored image.

The Phase 2 OCR spike measured the plan's preprocessing steps on the synthetic set (headline character accuracy):
none 99.7 %, median denoise 99.7 % (no gain, costs time), autocontrast 98.8 %, grayscale 98.0 %. Upscaling is not
needed either (store screenshots are 1080-1863 px wide, and the detector resizes to its own limit). So the only
step is RGB conversion; uploads and store images are already EXIF-transposed when they are cleaned
(app/storage/images.py). Boxes come back in pixels of the stored image.
"""

from PIL import Image

from app.ocr.engine import OcrLine


def prepare_for_ocr(image: Image.Image) -> Image.Image:
    return image if image.mode == "RGB" else image.convert("RGB")


def clamp_boxes(lines: list[OcrLine], size: tuple[int, int]) -> list[OcrLine]:
    """Boxes clamped to the image edges (detection boxes can reach a few pixels past them)."""
    width, height = size
    clamped: list[OcrLine] = []
    for line in lines:
        x, y, w, h = line.box
        left, top = min(max(0, x), width), min(max(0, y), height)
        right, bottom = min(max(0, x + w), width), min(max(0, y + h), height)
        clamped.append(OcrLine(line.text, line.confidence, (left, top, right - left, bottom - top)))
    return clamped
