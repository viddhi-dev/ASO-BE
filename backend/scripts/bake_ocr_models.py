"""Bakes the OCR models into the worker image at build time: nothing downloads at run time.

Creates the real engine once per script (RapidOCR downloads a model the first time it is configured with it, into
its own package folder inside /opt/venv) and reads a small drawn sample with each, so a broken model or a missing
system library fails the build instead of the first job. Run by backend/Dockerfile (worker targets only):

    python scripts/bake_ocr_models.py
"""

import logging
import sys
from pathlib import Path

import rapidocr
from PIL import Image, ImageDraw, ImageFont

from app.ocr.rapid import RECOGNITION, RapidOcrEngine

logger = logging.getLogger("bake_ocr_models")

SAMPLE_TEXT = "Hello World 123"
SAMPLE_SIZE_PX = (640, 120)
SAMPLE_FONT_PX = 48
BAKE_THREADS = 2
BYTES_PER_MB = 1_000_000


def _sample() -> Image.Image:
    image = Image.new("RGB", SAMPLE_SIZE_PX, "white")
    ImageDraw.Draw(image).text((20, 30), SAMPLE_TEXT, fill="black", font=ImageFont.load_default(size=SAMPLE_FONT_PX))
    return image


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sample = _sample()
    for script in RECOGNITION:
        engine = RapidOcrEngine(script, threads=BAKE_THREADS)
        lines = engine.read(sample)
        if not lines:
            logger.error("%s recognition read nothing (%s)", script, engine.models)
            return 1
        logger.info("baked %-10s %s: %r", script, engine.models, " ".join(line.text for line in lines))
    models_dir = Path(rapidocr.__file__).parent / "models"
    for model in sorted(models_dir.glob("*.onnx")):
        logger.info("model %s (%.1f MB)", model.name, model.stat().st_size / BYTES_PER_MB)
    return 0


if __name__ == "__main__":
    sys.exit(main())
