"""Checks the OCR test set itself: expected.json, the real-world manifest, fonts, metrics and the generator.
The layout split and clean-up it was tuned with are tested in tests/test_ocr.py."""

import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from tests.ocr_testset.cases import SIZES, TESTSET_DIR, load_cases
from tests.ocr_testset.metrics import TextScore, WordRecall, levenshtein, normalize_text

FONTS_DIR = TESTSET_DIR / "fonts"
MAX_FONTS_BYTES = 4_000_000
REAL_IMAGE_HOSTS = ("mzstatic.com", "play-lh.googleusercontent.com")


def test_expected_cases_cover_the_spec() -> None:
    cases = load_cases()
    languages = Counter(case.language for case in cases)
    assert len(cases) >= 40
    assert languages["en"] >= len(cases) // 2
    assert set(languages) >= {"en", "es", "pt", "fr", "de", "it", "nl", "tr", "id", "ru", "hi", "ar"}
    assert {(case.width, case.height) for case in cases} == SIZES
    assert {case.background for case in cases} == {"solid", "gradient", "photo"}
    assert {case.theme for case in cases} == {"light", "dark"}
    assert {case.align for case in cases} == {"center", "left"}


def test_fonts_are_small_and_licensed() -> None:
    fonts = [path for path in FONTS_DIR.iterdir() if path.suffix in {".ttf", ".otf"}]
    licences = " ".join(path.read_text("utf-8") for path in FONTS_DIR.glob("OFL-*.txt"))
    assert sum(path.stat().st_size for path in FONTS_DIR.iterdir()) <= MAX_FONTS_BYTES
    assert "SIL OPEN FONT LICENSE Version 1.1" in licences
    for font in fonts:
        assert font.name in licences, f"{font.name} has no licence file"


def test_real_manifest_is_valid() -> None:
    manifest = json.loads((TESTSET_DIR / "real_manifest.json").read_text("utf-8"))
    items = manifest["screenshots"]
    assert len(items) >= 30
    assert len({item["id"] for item in items}) == len(items)
    assert {item["store"] for item in items} == {"appStore", "play"}
    assert len({item["language"] for item in items}) >= 8
    for item in items:
        url = urlsplit(item["url"])
        assert url.scheme == "https"
        assert url.hostname is not None
        assert url.hostname.endswith(REAL_IMAGE_HOSTS), item["id"]
        assert item["headline"].strip(), item["id"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Track every habit,\nin one place!", "track every habit in one place"),
        ("İngilizce ARTIK", "ingilizce artik"),  # dotted I folds to i, dotless i stays different
        (f"Sprachlern{chr(0x2013)} methode", "sprachlern methode"),  # en dash
        ("مــرحبا", "مرحبا"),  # tatweel removed
        ("70 करोड़+", "70 करोड़"),  # Devanagari marks kept
    ],
)
def test_normalize_text(text: str, expected: str) -> None:
    assert normalize_text(text) == expected


def test_scores() -> None:
    assert levenshtein("kitten", "sitting") == 3
    score = TextScore()
    score.add("Sleep better tonight", "sleep better tonight.")
    score.add("Order food", "Order fod")
    assert score.exact_match == 0.5
    assert score.char_accuracy == pytest.approx(1 - 1 / (20 + 10))
    recall = WordRecall()
    recall.add("Plan meals for the week", ["Plan meals", "for week"])
    assert recall.recall == pytest.approx(4 / 5)


def test_generator_is_deterministic(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    from tests.ocr_testset.generate import LAYOUT_FILE, generate

    ids = ["en-06-workout", "ru-03-delivery"]
    first = generate(tmp_path / "a", ids)
    second = generate(tmp_path / "b", ids)
    assert [image.case.id for image in first.images] == ids
    for a, b in zip(first.images, second.images, strict=True):
        assert a.path.read_bytes() == b.path.read_bytes()
    layout = json.loads((tmp_path / "a" / LAYOUT_FILE).read_text("utf-8"))["images"]
    for image in layout:
        roles = Counter(line["role"] for line in image["lines"])
        assert roles["headline"] == 2
        for line in image["lines"]:
            x, y, w, h = line["box"]
            assert x >= 0, line
            assert y >= 0, line
            assert x + w <= image["width"], line
            assert y + h <= image["height"], line
