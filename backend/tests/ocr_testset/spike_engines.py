"""OCR spike engine adapters: PaddleOCR (paddlepaddle) and RapidOCR (ONNX Runtime) presets for the benchmark.

Spike only. The worker gets its own OCREngine adapter in app/ocr; both libraries are imported lazily, so this
module loads in an image that has only one of them.
"""

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from PIL import Image

DEFAULT_DET_LIMIT_SIDE_PX = 1280
DEFAULT_DET_LIMIT_TYPE = "max"  # "max": longest side scaled down to the limit; "min": shortest side scaled up to it
DEFAULT_THREADS = 4
DEFAULT_MAX_SIDE_PX = 10_000  # RapidOCR's own whole-image cap (its default is 2000); 10 000 leaves resizing to det
DEFAULT_REC_BATCH = 6  # text-line crops per recognition call (the RapidOCR and PaddleOCR default)


@dataclass(frozen=True, slots=True)
class OcrLine:
    text: str
    confidence: float
    box: tuple[int, int, int, int]  # x, y, w, h in image pixels


class OcrEngine(Protocol):
    def read(self, image: Image.Image) -> Sequence[Any]:
        """Lines with .text, .confidence and .box (x, y, w, h), in any order."""
        ...


type EngineFactory = Callable[[str], OcrEngine]


def _quad_to_box(points: Any) -> tuple[int, int, int, int]:
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    return (round(min(xs)), round(min(ys)), round(max(xs) - min(xs)), round(max(ys) - min(ys)))


def _bgr(image: Image.Image) -> Any:
    import numpy as np  # only the engine presets need numpy

    return np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])


# PP-OCR recognition model per language. Latin covers en/es/pt/fr/de/it/nl/tr/id.
PADDLE_REC_BY_SCRIPT = {
    "latin": "latin_PP-OCRv5_mobile_rec",
    "en": "en_PP-OCRv5_mobile_rec",
    "cyrillic": "eslav_PP-OCRv5_mobile_rec",
    "devanagari": "devanagari_PP-OCRv5_mobile_rec",
    "arabic": "arabic_PP-OCRv5_mobile_rec",
}
SCRIPT_BY_LANGUAGE = {
    "en": "en",
    "es": "latin",
    "pt": "latin",
    "fr": "latin",
    "de": "latin",
    "it": "latin",
    "nl": "latin",
    "tr": "latin",
    "id": "latin",
    "ru": "cyrillic",
    "hi": "devanagari",
    "ar": "arabic",
}


@dataclass(slots=True)
class EngineOptions:
    det_limit_side: int = DEFAULT_DET_LIMIT_SIDE_PX
    det_limit_type: str = DEFAULT_DET_LIMIT_TYPE
    threads: int = DEFAULT_THREADS
    rec_override: str | None = None  # force one recognition model for every language
    # paddlepaddle 3.3.1 + oneDNN fails on PP-OCRv5 ("ConvertPirAttribute2RuntimeAttribute not support"), so it is
    # off by default; --paddle-mkldnn turns it on for paddlepaddle builds where it works.
    paddle_mkldnn: bool = False
    max_side: int = DEFAULT_MAX_SIDE_PX
    rec_batch: int = DEFAULT_REC_BATCH


class PaddleEngine:
    """PaddleOCR 3.x on paddlepaddle CPU."""

    def __init__(self, language: str, det_model: str, rec_by_script: dict[str, str], options: EngineOptions) -> None:
        from paddleocr import PaddleOCR  # optional spike dependency

        script = SCRIPT_BY_LANGUAGE[language]
        rec = options.rec_override or rec_by_script.get(script, PADDLE_REC_BY_SCRIPT[script])
        self.models = f"{det_model} + {rec}"
        self._ocr = PaddleOCR(
            text_detection_model_name=det_model,
            text_recognition_model_name=rec,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_det_limit_side_len=options.det_limit_side,
            text_det_limit_type=options.det_limit_type,
            text_rec_score_thresh=0.0,
            text_recognition_batch_size=options.rec_batch,
            cpu_threads=options.threads,
            enable_mkldnn=options.paddle_mkldnn,
            device="cpu",
        )

    def read(self, image: Image.Image) -> list[OcrLine]:
        lines: list[OcrLine] = []
        for result in self._ocr.predict(_bgr(image)):
            for text, score, poly in zip(result["rec_texts"], result["rec_scores"], result["rec_polys"], strict=True):
                if text.strip():
                    lines.append(OcrLine(text=text, confidence=float(score), box=_quad_to_box(poly)))
        return lines


# RapidOCR recognition (version, language, model type) per script. PP-OCRv6 is one multilingual model for Latin
# scripts (and CJK); Cyrillic, Devanagari and Arabic exist only as PP-OCRv5 mobile models.
RAPID_REC_V5 = {
    "en": ("PP-OCRv5", "en", "mobile"),
    "latin": ("PP-OCRv5", "latin", "mobile"),
    "cyrillic": ("PP-OCRv5", "eslav", "mobile"),
    "devanagari": ("PP-OCRv5", "devanagari", "mobile"),
    "arabic": ("PP-OCRv5", "arabic", "mobile"),
}


class RapidEngine:
    """RapidOCR 3.x on ONNX Runtime (PP-OCR models converted to ONNX)."""

    def __init__(
        self,
        language: str,
        det: tuple[str, str, str],
        rec: dict[str, tuple[str, str, str]],
        options: EngineOptions,
    ) -> None:
        from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR

        script = SCRIPT_BY_LANGUAGE[language]
        rec_version, rec_lang, rec_type = rec.get(script, RAPID_REC_V5[script])
        if options.rec_override:
            rec_version, rec_lang, rec_type = options.rec_override.split("/")
        det_version, det_lang, det_type = det
        self.models = f"det {det_version} {det_type} + rec {rec_version} {rec_lang} {rec_type}"
        self._ocr = RapidOCR(
            params={
                "Global.use_cls": False,
                "Global.text_score": 0.0,
                "Global.max_side_len": options.max_side,  # 10 000 leaves resizing to the detector limit below
                "Global.log_level": "warning",
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Det.lang_type": LangDet(det_lang),
                "Det.model_type": ModelType(det_type),
                "Det.ocr_version": OCRVersion(det_version),
                "Det.limit_side_len": options.det_limit_side,
                "Det.limit_type": options.det_limit_type,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Rec.lang_type": LangRec(rec_lang),
                "Rec.model_type": ModelType(rec_type),
                "Rec.ocr_version": OCRVersion(rec_version),
                "Rec.rec_batch_num": options.rec_batch,
                "EngineConfig.onnxruntime.intra_op_num_threads": options.threads,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            }
        )

    def read(self, image: Image.Image) -> list[OcrLine]:
        output = self._ocr(_bgr(image))
        elapse = getattr(output, "elapse_list", None) or []
        self.last_stage_seconds = {"det": float(elapse[0]), "rec": float(elapse[-1])} if len(elapse) >= 2 else {}
        if output.boxes is None:
            return []
        return [
            OcrLine(text=text, confidence=float(score), box=_quad_to_box(box))
            for box, text, score in zip(output.boxes, output.txts, output.scores, strict=True)
            if text.strip()
        ]


def engine_factory(name: str, options: EngineOptions) -> EngineFactory:
    """A preset name, or \"module:factory\" for any adapter whose factory(language) returns an OcrEngine."""
    presets: dict[str, EngineFactory] = {
        "paddle-v5-mobile": lambda lang: PaddleEngine(lang, "PP-OCRv5_mobile_det", {}, options),
        "paddle-v5-server": lambda lang: PaddleEngine(
            lang, "PP-OCRv5_server_det", {"en": "PP-OCRv5_server_rec"}, options
        ),
        "paddle-v5-serverdet": lambda lang: PaddleEngine(lang, "PP-OCRv5_server_det", {}, options),
        **{
            f"paddle-v6-{size}": (
                lambda lang, size=size: PaddleEngine(
                    lang,
                    f"PP-OCRv6_{size}_det",
                    {"en": f"PP-OCRv6_{size}_rec", "latin": f"PP-OCRv6_{size}_rec"},
                    options,
                )
            )
            for size in ("tiny", "small", "medium")
        },
        "rapid-v5-mobile": lambda lang: RapidEngine(lang, ("PP-OCRv5", "ch", "mobile"), {}, options),
        "rapid-v5-server": lambda lang: RapidEngine(
            lang, ("PP-OCRv5", "ch", "server"), {"en": ("PP-OCRv5", "ch", "server")}, options
        ),
        "rapid-v5-serverdet": lambda lang: RapidEngine(lang, ("PP-OCRv5", "ch", "server"), {}, options),
        # PP-OCRv5 mobile detection (fastest det here) + PP-OCRv6 recognition for Latin scripts (en and latin);
        # Cyrillic, Devanagari and Arabic keep their PP-OCRv5 mobile recognition models.
        **{
            f"rapid-v5det-v6rec-{size}": (
                lambda lang, size=size: RapidEngine(
                    lang,
                    ("PP-OCRv5", "ch", "mobile"),
                    {"en": ("PP-OCRv6", "en", size), "latin": ("PP-OCRv6", "en", size)},
                    options,
                )
            )
            for size in ("tiny", "small")
        },
        **{
            f"rapid-v6-{size}": (
                lambda lang, size=size: RapidEngine(
                    lang,
                    ("PP-OCRv6", "en", size),
                    {"en": ("PP-OCRv6", "en", size), "latin": ("PP-OCRv6", "en", size)},
                    options,
                )
            )
            for size in ("tiny", "small", "medium")
        },
    }
    if name in presets:
        return presets[name]
    module_name, _, attr = name.partition(":")
    if not attr:
        raise SystemExit(f"unknown engine {name!r}: use one of {', '.join(presets)} or module:factory")
    factory: EngineFactory = getattr(importlib.import_module(module_name), attr)
    return factory
