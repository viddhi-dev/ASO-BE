"""Screenshot checks and re-encoding (app/storage/images.py): magic bytes, frames, sizes, bombs, metadata."""

import io

import pytest
from PIL import Image

from app.storage import images as images_module
from app.storage.images import (
    JPEG_QUALITY,
    MAX_PIXELS,
    MAX_SIDE_PX,
    MIN_SIDE_PX,
    ImageRejectedError,
    clean_image,
    decode_clean,
    sniff_format,
)
from tests.images import animated, image_bytes, jpeg_with_metadata, png_header_only, png_with_text


def _reason(data: bytes) -> str:
    with pytest.raises(ImageRejectedError) as caught:
        clean_image(data)
    return caught.value.reason


@pytest.mark.parametrize(
    ("data", "content_type", "extension"),
    [
        (image_bytes(fmt="PNG"), "image/png", "png"),
        (image_bytes(fmt="JPEG"), "image/jpeg", "jpg"),
        (image_bytes(fmt="WEBP"), "image/jpeg", "jpg"),  # WebP is stored as JPEG
    ],
)
def test_supported_formats_are_re_encoded(data: bytes, content_type: str, extension: str) -> None:
    clean = clean_image(data)

    assert (clean.width, clean.height) == (400, 800)
    assert (clean.content_type, clean.extension) == (content_type, extension)
    stored = Image.open(io.BytesIO(clean.data))
    assert stored.format == ("PNG" if extension == "png" else "JPEG")
    assert stored.mode == "RGB"
    assert clean.image.size == (400, 800)


def test_magic_bytes_decide_not_the_name() -> None:
    assert sniff_format(b"GIF89a....") is None
    assert sniff_format(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "WEBP"
    assert _reason(b"this is not an image, even if it is called shot.png") == "unsupported_media_type"
    assert _reason(image_bytes(fmt="GIF", mode="P", color=1)) == "unsupported_media_type"
    assert _reason(image_bytes(fmt="BMP")) == "unsupported_media_type"


@pytest.mark.parametrize("fmt", ["PNG", "WEBP"])
def test_animated_images_are_rejected(fmt: str) -> None:
    assert _reason(animated(fmt)) == "image_animated"


def test_multi_picture_jpeg_is_rejected() -> None:
    frames = [Image.new("RGB", (300, 300), color) for color in ("red", "blue")]
    buffer = io.BytesIO()
    frames[0].save(buffer, format="MPO", save_all=True, append_images=frames[1:])

    assert _reason(buffer.getvalue()) == "image_animated"


@pytest.mark.parametrize("size", [(MIN_SIDE_PX - 1, 800), (800, MIN_SIDE_PX - 1), (10, 10)])
def test_too_small(size: tuple[int, int]) -> None:
    assert _reason(image_bytes(size)) == "image_too_small"


def test_smallest_allowed_side_passes() -> None:
    assert clean_image(image_bytes((MIN_SIDE_PX, MIN_SIDE_PX))).width == MIN_SIDE_PX


@pytest.mark.parametrize("size", [(MAX_SIDE_PX + 1, 300), (300, MAX_SIDE_PX + 1)])
def test_too_large_side(size: tuple[int, int]) -> None:
    assert _reason(image_bytes(size, mode="L", color=0)) == "image_too_large"


def test_decompression_bomb_is_rejected_from_the_header() -> None:
    # 7000 x 7000 = 49 megapixels: sides are allowed, the pixel count is not. Nothing is decoded.
    assert MAX_PIXELS < 7000 * 7000
    assert _reason(png_header_only(7000, 7000)) == "image_too_large"
    # Far above Pillow's own limit (2 x MAX_IMAGE_PIXELS): Pillow refuses at open, same answer.
    assert _reason(png_header_only(30_000, 30_000)) == "image_too_large"


def test_corrupt_images_are_unreadable() -> None:
    png = image_bytes()
    jpeg = image_bytes(fmt="JPEG")

    assert _reason(png[:60]) == "image_unreadable"
    assert _reason(jpeg[: len(jpeg) // 2]) == "image_unreadable"
    assert _reason(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64) == "image_unreadable"
    assert _reason(b"RIFF\x10\x00\x00\x00WEBPjunkjunk") == "image_unreadable"


def test_exif_orientation_is_applied_and_all_metadata_is_stripped() -> None:
    source = jpeg_with_metadata((300, 240))
    assert Image.open(io.BytesIO(source)).getexif()  # the source really carries EXIF

    clean = clean_image(source)

    assert (clean.width, clean.height) == (240, 300)  # turned 90 degrees
    stored = Image.open(io.BytesIO(clean.data))
    assert dict(stored.getexif()) == {}
    assert "exif" not in stored.info
    assert "icc_profile" not in stored.info
    # The white corner was top-left before turning clockwise: now it is top-right.
    assert stored.getpixel((stored.width - 5, 5))[0] > 200


def test_png_text_chunks_are_stripped() -> None:
    stored = Image.open(io.BytesIO(clean_image(png_with_text()).data))

    assert "Author" not in stored.info
    assert not getattr(stored, "text", {})


def test_transparency_is_flattened_on_white() -> None:
    clean = clean_image(image_bytes((300, 300), mode="RGBA", color=(0, 0, 0, 0)))

    assert Image.open(io.BytesIO(clean.data)).getpixel((299, 299)) == (255, 255, 255)


@pytest.mark.parametrize(("mode", "color"), [("L", 128), ("P", 5), ("CMYK", (0, 0, 0, 0)), ("I;16", 40_000)])
def test_other_modes_become_rgb(mode: str, color: object) -> None:
    fmt = "JPEG" if mode == "CMYK" else "PNG"
    clean = clean_image(image_bytes((300, 300), fmt=fmt, mode=mode, color=color))

    stored = Image.open(io.BytesIO(clean.data))
    assert stored.mode == "RGB"
    if mode == "I;16":
        assert stored.getpixel((0, 0))[0] == 40_000 // 256  # scaled, not clipped to white


def test_jpeg_quality_constant() -> None:
    assert JPEG_QUALITY == 92


def test_decode_clean_reads_stored_images() -> None:
    clean = clean_image(image_bytes(fmt="JPEG"))

    image = decode_clean(clean.data)

    assert image.mode == "RGB"
    assert image.size == (400, 800)


def _noise(size: tuple[int, int], fmt: str, **save: object) -> bytes:
    """High-entropy pixels: the case where re-encoding at quality 92 grows a low-quality JPEG 2-3x."""
    import random

    rng = random.Random(1)  # noqa: S311 -- test pixels, not cryptography; seeded so the sizes are stable
    image = Image.frombytes("RGB", size, rng.randbytes(size[0] * size[1] * 3))
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **save)
    return buffer.getvalue()


def test_clean_file_never_exceeds_the_upload_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    source = _noise((600, 600), "JPEG", quality=30)  # about 100 KB; at quality 92 about 350 KB
    cap = 250_000  # quality 92 does not fit, the first fallback (80, about 240 KB) does
    monkeypatch.setattr(images_module, "MAX_IMAGE_BYTES", cap)

    clean = clean_image(source)

    assert len(source) < cap
    assert len(clean.data) <= cap
    assert clean.content_type == "image/jpeg"


def test_png_over_the_cap_becomes_a_jpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    source = _noise((600, 600), "PNG")  # about 1 MB as PNG, about 350 KB as JPEG 92
    monkeypatch.setattr(images_module, "MAX_IMAGE_BYTES", 500_000)

    clean = clean_image(source)

    assert (clean.content_type, clean.extension) == ("image/jpeg", "jpg")
    assert len(clean.data) <= 500_000


def test_image_that_never_fits_the_cap_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(images_module, "MAX_IMAGE_BYTES", 150_000)  # even quality 70 is about 200 KB

    with pytest.raises(ImageRejectedError) as caught:
        clean_image(_noise((600, 600), "JPEG", quality=30))

    assert caught.value.reason == "image_too_large"
