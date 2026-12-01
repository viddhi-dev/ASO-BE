"""Screenshot image checks and re-encoding (plan section 8). Pure: bytes in, clean bytes out, no I/O.

Every image that reaches storage or OCR (an upload or a downloaded store screenshot) goes through
clean_image(): type by magic bytes, size, frame count and pixel limits before decoding, EXIF orientation
applied, all metadata dropped, RGB, and a fresh PNG or JPEG. The clean file is never larger than the upload cap:
re-encoding a low-quality JPEG at quality 92 grows it 2-3x (measured on noisy content), so a file over the cap is
encoded again at a lower quality, and rejected if even that does not fit.
"""

import io
import warnings
from dataclasses import dataclass, field
from typing import Literal

from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MIN_SIDE_PX = 200
MAX_SIDE_PX = 8000
# Decompression-bomb guard: a tiny file can declare a huge canvas. Checked from the header, before decoding.
MAX_PIXELS = 40_000_000
JPEG_QUALITY = 92
# Tried in turn when the clean file would be larger than MAX_IMAGE_BYTES (a PNG over the cap becomes a JPEG).
FALLBACK_JPEG_QUALITIES = (80, 70)
# 16-bit grey values scale to 8 bits by this factor.
_SIXTEEN_TO_EIGHT_BIT = 1 / 256

# Pillow's own guard as a second line (it raises above 2 x this when opening). clean_image() rejects anything
# above MAX_PIXELS itself, so Pillow's warning between 1 x and 2 x carries no news.
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

type SourceFormat = Literal["PNG", "JPEG", "WEBP"]
type ContentType = Literal["image/png", "image/jpeg"]
type RejectReason = Literal[
    "unsupported_media_type", "image_unreadable", "image_too_small", "image_too_large", "image_animated"
]

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"


class ImageRejectedError(ValueError):
    """`reason` is the 422 details[].type, or "unsupported_media_type" (415)."""

    def __init__(self, reason: RejectReason, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


@dataclass(frozen=True, slots=True)
class CleanImage:
    data: bytes
    width: int
    height: int
    content_type: ContentType
    extension: Literal["png", "jpg"]
    image: Image.Image = field(repr=False, compare=False)  # the clean RGB pixels, for OCR without a re-decode


def sniff_format(data: bytes) -> SourceFormat | None:
    """Image type from the first bytes only; the file name and the declared type are never trusted."""
    if data.startswith(_PNG_MAGIC):
        return "PNG"
    if data.startswith(_JPEG_MAGIC):
        return "JPEG"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def _check_dimensions(width: int, height: int) -> None:
    if min(width, height) < MIN_SIDE_PX:
        raise ImageRejectedError(
            "image_too_small", f"Image is {width}x{height} px; each side must be at least {MIN_SIDE_PX} px"
        )
    if max(width, height) > MAX_SIDE_PX or width * height > MAX_PIXELS:
        raise ImageRejectedError(
            "image_too_large",
            f"Image is {width}x{height} px; each side can be at most {MAX_SIDE_PX} px and the whole image "
            f"at most {MAX_PIXELS // 1_000_000} megapixels",
        )


def _to_srgb(image: Image.Image, icc: bytes | None) -> Image.Image:
    """Convert colors from an embedded RGB ICC profile (iPhone screenshots are Display P3) before it is dropped."""
    if not icc:
        return image
    try:
        source = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        converted = ImageCms.profileToProfile(image, source, ImageCms.createProfile("sRGB"), outputMode="RGB")
    except (ImageCms.PyCMSError, OSError, ValueError):
        return image  # a broken profile, or one for another color space (CMYK): keep the pixels as they are
    return converted if converted is not None else image


def _to_rgb(image: Image.Image) -> Image.Image:
    """sRGB with transparency flattened on white and 16-bit grey scaled to 8 bits."""
    icc = image.info.get("icc_profile")
    if image.mode in {"I", "I;16", "I;16B", "I;16L", "I;16N"}:
        image = image.convert("I").point(lambda value: value * _SIXTEEN_TO_EIGHT_BIT).convert("L")
    has_alpha = image.mode in {"RGBA", "LA", "PA", "La", "RGBa"} or (image.mode == "P" and "transparency" in image.info)
    if has_alpha:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        rgb = image if image.mode == "RGB" else image.convert("RGB")
    return _to_srgb(rgb, icc if image.mode != "CMYK" else None)


def _open(data: bytes, source: SourceFormat) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data), formats=[source])
    except Image.DecompressionBombError as exc:
        raise ImageRejectedError("image_too_large", f"Image is larger than {MAX_PIXELS:,} pixels") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageRejectedError("image_unreadable", "The image file is damaged or not a valid image") from exc
    if getattr(image, "n_frames", 1) > 1:
        raise ImageRejectedError("image_animated", "Animated or multi-frame images are not supported")
    return image


def _encoded(image: Image.Image, source: SourceFormat) -> tuple[bytes, ContentType, Literal["png", "jpg"]]:
    """PNG for PNG sources, otherwise JPEG; at most MAX_IMAGE_BYTES (see the module docstring)."""
    if source == "PNG":
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        if buffer.tell() <= MAX_IMAGE_BYTES:
            return buffer.getvalue(), "image/png", "png"
    for quality in (JPEG_QUALITY, *FALLBACK_JPEG_QUALITIES):
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        if buffer.tell() <= MAX_IMAGE_BYTES:
            return buffer.getvalue(), "image/jpeg", "jpg"
    raise ImageRejectedError(
        "image_too_large", f"The cleaned image would be larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MB"
    )


def clean_image(data: bytes) -> CleanImage:
    """Validate and re-encode one image. Raises ImageRejectedError. CPU-bound: call it from a thread."""
    source = sniff_format(data)
    if source is None:
        raise ImageRejectedError("unsupported_media_type", "Only PNG, JPEG and WebP images are supported")
    image = _open(data, source)
    _check_dimensions(*image.size)  # from the header: nothing is decoded yet
    try:
        image.load()
        oriented = ImageOps.exif_transpose(image) or image
    except (OSError, SyntaxError, ValueError, EOFError) as exc:
        raise ImageRejectedError("image_unreadable", "The image file is damaged or not a valid image") from exc
    rgb = _to_rgb(oriented)

    # A fresh image holds the pixels only: no EXIF, ICC, XMP, text chunks or other metadata survive.
    clean = Image.new("RGB", rgb.size)
    clean.paste(rgb)
    del image, oriented, rgb
    encoded, content_type, extension = _encoded(clean, source)
    return CleanImage(encoded, clean.width, clean.height, content_type, extension, clean)


def decode_clean(data: bytes) -> Image.Image:
    """Decode an image that clean_image() produced (stored uploads) for OCR. CPU-bound: call it from a thread."""
    image = Image.open(io.BytesIO(data), formats=["PNG", "JPEG"])
    image.load()
    return image if image.mode == "RGB" else image.convert("RGB")
