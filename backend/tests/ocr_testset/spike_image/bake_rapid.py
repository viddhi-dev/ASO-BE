"""Downloads the RapidOCR models the OCR spike chose into the image, so nothing is downloaded at run time.

Chosen set: PP-OCRv5 mobile detection, PP-OCRv6 tiny recognition (en and Latin-script languages) and PP-OCRv5 mobile
recognition for Cyrillic (eslav), Devanagari and Arabic. The spike image (aso-toolkit/ocr-spike-rapid:models)
baked every model it compared; this list is the subset the worker needs.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR

_image = Image.new("RGB", (640, 120), "white")
ImageDraw.Draw(_image).text((20, 30), "Hello World 123", fill="black", font=ImageFont.load_default(size=48))
SAMPLE = np.ascontiguousarray(np.asarray(_image)[:, :, ::-1])
V5, V6 = OCRVersion.PPOCRV5, OCRVersion.PPOCRV6
RECOGNITION = [
    (V6, LangRec.EN, ModelType.TINY),
    (V5, LangRec.ESLAV, ModelType.MOBILE),
    (V5, LangRec.DEVANAGARI, ModelType.MOBILE),
    (V5, LangRec.ARABIC, ModelType.MOBILE),
]

for version, language, model_type in RECOGNITION:
    engine = RapidOCR(
        params={
            "Global.use_cls": False,
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Det.lang_type": LangDet.CH,
            "Det.model_type": ModelType.MOBILE,
            "Det.ocr_version": V5,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.lang_type": language,
            "Rec.model_type": model_type,
            "Rec.ocr_version": version,
        }
    )
    output = engine(SAMPLE)
    assert output.txts, f"{language.value} recognition did not run"
    print("ok", version.value, language.value, model_type.value, flush=True)
