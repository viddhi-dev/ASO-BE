"""The one OCREngine interface (decision 19) and the factory that picks an engine from settings.

Engines run in the worker only. An engine is created per language on first use and then kept, so the worker
loads only the models of the languages its jobs ask for.
"""

import threading
from dataclasses import dataclass
from typing import Protocol

from PIL import Image


@dataclass(frozen=True, slots=True)
class OcrLine:
    """One line of text as the engine read it."""

    text: str
    confidence: float  # 0..1
    box: tuple[int, int, int, int]  # x, y, width, height in pixels of the image passed to read()


class OCREngine(Protocol):
    name: str

    def read(self, image: Image.Image) -> list[OcrLine]:
        """Text lines of one RGB image. Blocking and CPU-bound: the worker calls it from a thread."""
        ...


class UnknownOcrEngineError(ValueError):
    pass


_engines: dict[tuple[str, str], OCREngine] = {}
# Jobs create engines from worker threads: two jobs asking for a new language at once must not load it twice.
_engines_lock = threading.Lock()


def get_ocr_engine(name: str, language: str) -> OCREngine:
    """The engine for one language, created on first use and then reused (models load once per language).
    Blocking (a real engine loads its models for 1-2 s): async code calls it through asyncio.to_thread."""
    with _engines_lock:
        engine = _engines.get((name, language))
        if engine is None:
            engine = _engines[(name, language)] = _create(name, language)
        return engine


def _create(name: str, language: str) -> OCREngine:
    """Engines are imported inside their branch: RapidOCR pulls in ONNX Runtime and OpenCV, which only the worker
    image installs (the uv "ocr" dependency group). The API and most tests never need them."""
    if name == "fake":
        from app.ocr.fake import FakeOcrEngine

        return FakeOcrEngine()
    if name == "rapid":
        from app.core.config import get_settings
        from app.ocr.rapid import engine_for_language

        return engine_for_language(language, get_settings().ocr_threads)
    raise UnknownOcrEngineError(f"Unknown OCR engine {name!r}")
