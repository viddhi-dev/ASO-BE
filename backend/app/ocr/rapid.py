"""RapidOCR engine (OCR_ENGINE=rapid): PP-OCR models on ONNX Runtime, CPU only. Worker image only.

Chosen by the Phase 2 OCR spike (decision 19) over PaddleOCR (same models, 2x RAM, 2x image size, slower):
- Detection: PP-OCRv5 mobile for every language.
- Recognition: PP-OCRv6 tiny for Latin scripts (12x faster than PP-OCRv5 mobile Latin, 0.3-0.9 points less
  accurate); PP-OCRv5 mobile for Cyrillic (eslav), Devanagari and Arabic (no PP-OCRv6 model exists for them).
- Synthetic set 99.4 % headline character accuracy, real store set 94.6 %; 10 images in 8-10 s on 4 cores;
  peak RSS about 0.6 GB with every language loaded.

The models are baked into the worker image at build time (scripts/bake_ocr_models.py), so nothing downloads at
run time. Inference runs one image at a time per process: the engine already uses every core, and two images at
once were slower in the spike (24 s vs 16 s for 10 images) and need twice the memory.
"""

import threading
from dataclasses import dataclass
from functools import cache

import numpy as np
import onnxruntime
from PIL import Image
from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR

from app.ocr.engine import OcrLine
from app.ocr.languages import OCR_SCRIPTS, Script


@dataclass(frozen=True, slots=True)
class ModelSpec:
    version: str  # RapidOCR OCRVersion value
    language: str  # LangDet / LangRec value
    model_type: str  # ModelType value


DETECTION = ModelSpec("PP-OCRv5", "ch", "mobile")
RECOGNITION: dict[Script, ModelSpec] = {
    "latin": ModelSpec("PP-OCRv6", "en", "tiny"),  # one multilingual model for every Latin-script language
    "cyrillic": ModelSpec("PP-OCRv5", "eslav", "mobile"),
    "devanagari": ModelSpec("PP-OCRv5", "devanagari", "mobile"),
    "arabic": ModelSpec("PP-OCRv5", "arabic", "mobile"),  # needs python-bidi (the rapidocr[rtl] extra)
}

# Detector input: the long side is scaled down to this. 960 is faster (about 6 s for 10 images) but loses 3 points
# on real screenshots (ru and hi most: small captions merge or split), so 1280.
DET_LIMIT_SIDE_PX = 1280
DET_LIMIT_TYPE = "max"
# RapidOCR's own whole-image cap (its default 2000 would shrink tall screenshots before the detector does).
MAX_SIDE_PX = 10_000
# Text-line crops per recognition call. 16 changes the padding and lowered a Cyrillic line from 0.63 to 0.55.
REC_BATCH_SIZE = 6
# Every line is returned; the clean-up drops lines under MIN_LINE_CONFIDENCE itself.
MIN_TEXT_SCORE = 0.0
INTER_OP_THREADS = 1

_INFERENCE_LOCK = threading.Lock()

# ONNX Runtime 1.32 has usage telemetry (it stores a device ID under ~/.cache/Microsoft). The worker reports
# nothing to third parties, so it is turned off before any session is created.
onnxruntime.disable_telemetry_events()


def _quad_to_box(points: np.ndarray) -> tuple[int, int, int, int]:
    xs, ys = points[:, 0], points[:, 1]
    left, top = float(xs.min()), float(ys.min())
    return round(left), round(top), round(float(xs.max()) - left), round(float(ys.max()) - top)


class RapidOcrEngine:
    """One detector and one recognizer for one script, kept warm (cold load 1.4-1.8 s, first call about 0.9 s)."""

    name = "rapid"

    def __init__(self, script: Script, threads: int) -> None:
        recognition = RECOGNITION[script]
        self.models = (
            f"det {DETECTION.version} {DETECTION.model_type} + "
            f"rec {recognition.version} {recognition.language} {recognition.model_type}"
        )
        self._ocr = RapidOCR(
            params={
                "Global.use_cls": False,  # store captions are upright
                "Global.text_score": MIN_TEXT_SCORE,
                "Global.max_side_len": MAX_SIDE_PX,
                "Global.log_level": "warning",
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Det.lang_type": LangDet(DETECTION.language),
                "Det.model_type": ModelType(DETECTION.model_type),
                "Det.ocr_version": OCRVersion(DETECTION.version),
                "Det.limit_side_len": DET_LIMIT_SIDE_PX,
                "Det.limit_type": DET_LIMIT_TYPE,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Rec.lang_type": LangRec(recognition.language),
                "Rec.model_type": ModelType(recognition.model_type),
                "Rec.ocr_version": OCRVersion(recognition.version),
                "Rec.rec_batch_num": REC_BATCH_SIZE,
                "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                "EngineConfig.onnxruntime.inter_op_num_threads": INTER_OP_THREADS,
            }
        )

    def read(self, image: Image.Image) -> list[OcrLine]:
        bgr = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
        with _INFERENCE_LOCK:
            output = self._ocr(bgr)
        if output.boxes is None or output.txts is None or output.scores is None:
            return []
        return [
            OcrLine(text, float(score), _quad_to_box(np.asarray(box)))
            for box, text, score in zip(output.boxes, output.txts, output.scores, strict=True)
            if text.strip()
        ]


@cache
def engine_for_language(language: str, threads: int) -> RapidOcrEngine:
    """Languages of one script share one engine: the nine Latin-script languages load one model, not nine."""
    return _engine_for_script(OCR_SCRIPTS[language], threads)


@cache
def _engine_for_script(script: Script, threads: int) -> RapidOcrEngine:
    return RapidOcrEngine(script, threads)
