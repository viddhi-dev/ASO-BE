"""Generated test images (bytes), so no binary fixture files are needed."""

import io
import struct
import zlib

from PIL import Image, ImageCms, ImageDraw
from PIL.PngImagePlugin import PngInfo

ORIENTATION_TAG = 0x0112
ROTATE_90_CW = 6  # EXIF orientation: the stored pixels must be turned 90 degrees clockwise to display


def image_bytes(
    size: tuple[int, int] = (400, 800),
    *,
    fmt: str = "PNG",
    mode: str = "RGB",
    color: object = (30, 90, 200),
    **save: object,
) -> bytes:
    image = Image.new(mode, size, color)  # type: ignore[arg-type]  # Pillow accepts many color forms
    if mode in {"RGB", "RGBA"} and min(size) >= 40:
        ImageDraw.Draw(image).rectangle((10, 10, size[0] // 2, size[1] // 4), fill="white")  # not a flat image
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **save)
    return buffer.getvalue()


def jpeg_with_metadata(size: tuple[int, int] = (300, 240)) -> bytes:
    """A JPEG with EXIF orientation "rotate 90 CW", a GPS-like tag and an sRGB ICC profile."""
    image = Image.new("RGB", size, (200, 40, 40))
    ImageDraw.Draw(image).rectangle((0, 0, 20, 20), fill="white")
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = ROTATE_90_CW
    exif[0x010F] = "PhoneMaker"  # Make
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif, icc_profile=icc)
    return buffer.getvalue()


def png_with_text(size: tuple[int, int] = (300, 300)) -> bytes:
    info = PngInfo()
    info.add_text("Author", "someone@example.com")
    return image_bytes(size, pnginfo=info)


def animated(fmt: str, size: tuple[int, int] = (300, 300)) -> bytes:
    frames = [Image.new("RGB", size, color) for color in ((255, 0, 0), (0, 255, 0))]
    buffer = io.BytesIO()
    frames[0].save(buffer, format=fmt, save_all=True, append_images=frames[1:], duration=100, loop=0)
    return buffer.getvalue()


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png_header_only(width: int, height: int) -> bytes:
    """A tiny PNG that declares a huge canvas (a decompression bomb): only the header is valid."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)  # 8-bit greyscale
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(b"\x00" * 16))
        + _chunk(b"IEND", b"")
    )
