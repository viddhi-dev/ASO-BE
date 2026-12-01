"""The real OCR engine (RapidOCR) through the worker's pipeline on the synthetic test set: headline accuracy, the
headline / subheadline / UI split, speed and memory (plan section 20 quality bar).

Marked "ocr": the engine is in the uv group "ocr", which only the worker image installs. Run it there:

    docker compose exec -T worker pytest -q -m ocr

Elsewhere (the api container, CI) the whole module is skipped. The measured numbers are printed at the end.
"""

import json
import os
import resource
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from app.ocr.engine import get_ocr_engine
from app.ocr.layout import ScreenshotText
from app.workers.ocr_step import read_screenshot
from tests.ocr_testset.cases import Case, load_cases
from tests.ocr_testset.generate import LAYOUT_FILE, generate
from tests.ocr_testset.metrics import TextScore

# get_ocr_engine imports the engine lazily, so the imports above work without it; skip before any test runs.
pytest.importorskip("rapidocr", reason="the OCR engine is installed only in the worker image (uv group 'ocr')")

pytestmark = pytest.mark.ocr

MIN_HEADLINE_CHAR_ACCURACY = 0.95  # plan section 20
MIN_LANGUAGE_HEADLINE_CHAR_ACCURACY = 0.9  # each language on its own (2-23 images each)
MIN_ROLE_ACCURACY = 0.95  # rows whose role matches the drawn line they lie on
LATENCY_SAMPLE = 10
LATENCY_TARGET_SECONDS = 15.0  # plan section 20, 4 vCPU
# The test fails only well past the target: a shared dev host or CI runner is noisy. The number is printed.
# CI raises it (.github/workflows/ocr.yml): a hosted runner may have only 2 vCPU.
LATENCY_LIMIT_SECONDS = float(os.environ.get("OCR_TEST_LATENCY_LIMIT_SECONDS", "30"))
MAX_PEAK_RSS_MIB = 1536  # the worker container is capped at 2 GB (docker-compose.yml)
ROLE_OVERLAP = 0.5  # share of an OCR row's box that must lie on a drawn line to be judged against it
KIB_PER_MIB = 1024


@dataclass(slots=True)
class SyntheticRun:
    cases: list[Case]
    texts: dict[str, ScreenshotText] = field(default_factory=dict)
    drawn: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    first_images_seconds: float = 0.0
    seconds: list[float] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def _open(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory: pytest.TempPathFactory) -> SyntheticRun:
    out_dir = tmp_path_factory.mktemp("ocr-synthetic")
    generated = generate(out_dir)
    layout = {item["id"]: item for item in _read_layout(out_dir)}
    run = SyntheticRun(cases=[image.case for image in generated.images], skipped=generated.skipped)
    images = {image.case.id: _open(image.path) for image in generated.images}
    # Load and warm one engine per language first (cold load and first call are not latency, as in the worker).
    for case in run.cases:
        get_ocr_engine("rapid", case.language).read(images[case.id])
    started = time.perf_counter()
    for index, case in enumerate(run.cases):
        image_started = time.perf_counter()
        run.texts[case.id] = read_screenshot(get_ocr_engine("rapid", case.language), images[case.id], case.language)
        run.seconds.append(time.perf_counter() - image_started)
        if index + 1 == LATENCY_SAMPLE:
            run.first_images_seconds = time.perf_counter() - started
        run.drawn[case.id] = layout[case.id]["lines"]
    return run


def _read_layout(out_dir: Path) -> list[dict[str, Any]]:
    images: list[dict[str, Any]] = json.loads((out_dir / LAYOUT_FILE).read_text("utf-8"))["images"]
    return images


def _overlap(inner: tuple[int, int, int, int] | list[int], outer: list[int]) -> float:
    ix = max(0, min(inner[0] + inner[2], outer[0] + outer[2]) - max(inner[0], outer[0]))
    iy = max(0, min(inner[1] + inner[3], outer[1] + outer[3]) - max(inner[1], outer[1]))
    return ix * iy / max(inner[2] * inner[3], 1)


def _role_counts(run: SyntheticRun) -> tuple[int, int]:
    """(rows judged, rows whose role is the role of the drawn line they lie on)."""
    judged = correct = 0
    for case in run.cases:
        for row in run.texts[case.id].lines:
            best = max(run.drawn[case.id], key=lambda drawn: _overlap(row.box, drawn["box"]), default=None)
            if best is None or _overlap(row.box, best["box"]) < ROLE_OVERLAP:
                continue
            judged += 1
            correct += row.role == best["role"]
    return judged, correct


def _scores(run: SyntheticRun) -> tuple[TextScore, TextScore, dict[str, TextScore]]:
    headline, subheadline = TextScore(), TextScore()
    per_language: dict[str, TextScore] = defaultdict(TextScore)
    for case in run.cases:
        text = run.texts[case.id]
        headline.add(case.headline, text.headline)
        subheadline.add(case.subheadline, text.subheadline)
        per_language[case.language].add(case.headline, text.headline)
    return headline, subheadline, per_language


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / KIB_PER_MIB  # Linux reports KiB


def test_every_case_was_drawn(synthetic: SyntheticRun) -> None:
    assert synthetic.skipped == [], "Arabic and Hindi cases need FriBiDi (libfribidi0, worker-dev image)"
    assert len(synthetic.cases) == len(load_cases())


def test_headline_accuracy(synthetic: SyntheticRun) -> None:
    headline, _, per_language = _scores(synthetic)

    assert headline.char_accuracy >= MIN_HEADLINE_CHAR_ACCURACY
    low = {language: round(score.char_accuracy, 3) for language, score in per_language.items()}
    assert all(score >= MIN_LANGUAGE_HEADLINE_CHAR_ACCURACY for score in low.values()), low


def test_role_split(synthetic: SyntheticRun) -> None:
    judged, correct = _role_counts(synthetic)

    assert judged > 0
    assert correct / judged >= MIN_ROLE_ACCURACY


def test_ten_images_speed(synthetic: SyntheticRun) -> None:
    assert len(synthetic.cases) >= LATENCY_SAMPLE
    assert synthetic.first_images_seconds < LATENCY_LIMIT_SECONDS


def test_peak_memory() -> None:
    assert _peak_rss_mib() < MAX_PEAK_RSS_MIB


def test_languages_of_one_script_share_an_engine() -> None:
    assert get_ocr_engine("rapid", "en") is get_ocr_engine("rapid", "de")
    assert get_ocr_engine("rapid", "ru") is not get_ocr_engine("rapid", "en")


def test_report(synthetic: SyntheticRun, capsys: pytest.CaptureFixture[str]) -> None:
    """Prints the measurements (runs last in this module)."""
    headline, subheadline, per_language = _scores(synthetic)
    judged, correct = _role_counts(synthetic)
    roles = Counter(row.role for text in synthetic.texts.values() for row in text.lines)
    misses = [
        f"  {case.id}: expected {case.headline!r} got {synthetic.texts[case.id].headline!r}"
        for case in synthetic.cases
        if _missed(case, synthetic.texts[case.id])
    ]
    lines = [
        "",
        f"OCR synthetic set: {len(synthetic.cases)} images",
        f"  headline char accuracy {headline.char_accuracy:.1%}, exact match {headline.exact_match:.1%}",
        f"  subheadline char accuracy {subheadline.char_accuracy:.1%}, exact match {subheadline.exact_match:.1%}",
        f"  role split accuracy {correct / max(judged, 1):.1%} of {judged} rows ({dict(roles)})",
        "  per language headline char accuracy: "
        + ", ".join(f"{language} {score.char_accuracy:.1%}" for language, score in sorted(per_language.items())),
        f"  first {LATENCY_SAMPLE} images: {synthetic.first_images_seconds:.1f} s"
        f" (target < {LATENCY_TARGET_SECONDS:.0f} s)"
        f", mean {sum(synthetic.seconds) / len(synthetic.seconds):.2f} s, max {max(synthetic.seconds):.2f} s per image",
        f"  peak RSS of this process: {_peak_rss_mib():.0f} MiB",
        "  headline misses:",
        *misses,
    ]
    with capsys.disabled():
        print("\n".join(lines))


def _missed(case: Case, text: ScreenshotText) -> bool:
    score = TextScore()
    score.add(case.headline, text.headline)
    return score.exact == 0
