"""OCR benchmark CLI: runs an OCR engine over the synthetic or real screenshot test set and prints accuracy,
speed and memory.

Run from /app inside a container that has the engine installed (PYTHONPATH=/app):

    python scripts/ocr_benchmark.py --set synthetic --engine app      # the worker's engine (OCR_ENGINE=rapid)
    python scripts/ocr_benchmark.py --set real --engine app --cache-dir /tmp/ocr-real
    python scripts/ocr_benchmark.py --set synthetic --engine rapid-v5-mobile          # a spike preset
    python scripts/ocr_benchmark.py --set real --rescore results/real-rapid.json --layout mymodule:split

--engine takes a spike preset (tests/ocr_testset/spike_engines.py) or "module:factory", where factory(language)
returns any object with read(image) -> list of lines (text, confidence, box); "app" is the worker's real engine
(app/ocr/rapid.py). By default the clean-up and layout split are the worker's own (app/ocr/clean.py, layout.py).
The layout split is pluggable (--layout): a function (lines, width, height, rtl, brand) -> LayoutSplit, and so is
the per-language text clean-up (--clean, a function (text, language) -> text, or "none"). --rescore re-runs only
clean-up, layout split and scoring on the OCR lines saved by an earlier --json run: no engine, no downloads,
seconds instead of minutes. --parallel N reads N images at once through one shared engine and reports the wall
time of the first 10 images (the plan's latency budget).
"""

import argparse
import importlib
import io
import json
import logging
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageOps

from app.ocr.clean import clean_text
from app.ocr.engine import OcrLine as LayoutLine
from app.ocr.layout import brand_words, split_layout
from app.ocr.thresholds import MIN_LINE_CONFIDENCE
from tests.ocr_testset.metrics import TextScore, WordRecall, normalize_text
from tests.ocr_testset.spike_engines import (
    DEFAULT_DET_LIMIT_SIDE_PX,
    DEFAULT_DET_LIMIT_TYPE,
    DEFAULT_MAX_SIDE_PX,
    DEFAULT_REC_BATCH,
    DEFAULT_THREADS,
    EngineFactory,
    EngineOptions,
    OcrEngine,
    engine_factory,
)

logger = logging.getLogger("ocr_benchmark")

REAL_MANIFEST = Path(__file__).resolve().parent.parent / "tests" / "ocr_testset" / "real_manifest.json"
LATENCY_SAMPLE = 10  # the plan's budget: 10 screenshots in < 15 s on 4 vCPU
DOWNLOAD_TIMEOUT_SECONDS = 10.0
UPSCALE_MIN_SHORT_SIDE_PX = 1000
OVERLAP_FOR_ORACLE = 0.5  # share of an OCR box that must lie inside a drawn caption line to count as that line
KIB_PER_MIB = 1024
RTL_LANGUAGES = frozenset({"ar"})


@dataclass(frozen=True, slots=True)
class LayoutSplit:
    headline: str
    subheadline: str
    ui: tuple[str, ...]
    roles: tuple[str, ...]  # one per input line, in input order ("ui" for lines the clean-up dropped)


def app_layout(
    lines: Sequence[LayoutLine], width: int, height: int, rtl: bool = False, brand: str | None = None
) -> LayoutSplit:
    """The worker's split (app/ocr/layout.py) after its line filter (app/ocr/clean.py); text is already cleaned."""
    kept = [
        line
        for line in lines
        if line.confidence >= MIN_LINE_CONFIDENCE
        and line.box[2] > 0
        and line.box[3] > 0
        and any(char.isalnum() for char in line.text)
    ]
    text = split_layout(kept, width, height, rtl=rtl, brand=brand)

    def role(line: LayoutLine) -> str:  # the row whose box holds this line's centre
        cx, cy = line.box[0] + line.box[2] / 2, line.box[1] + line.box[3] / 2
        for row in text.lines:
            x, y, w, h = row.box
            if x <= cx <= x + w and y <= cy <= y + h:
                return row.role
        return "ui"

    return LayoutSplit(text.headline, text.subheadline, tuple(text.ui_text), tuple(role(line) for line in lines))


def app_engine(language: str) -> "OcrEngine":
    """The worker's real engine with the threads from settings (OCR_THREADS)."""
    from app.ocr.engine import get_ocr_engine

    engine: OcrEngine = get_ocr_engine("rapid", language)
    return engine


type LayoutFn = Callable[[Sequence[LayoutLine], int, int, bool, str | None], LayoutSplit]  # + rtl, brand
type CleanFn = Callable[[str, str], str]  # text, language -> text


def _load(name: str) -> Any:
    module_name, _, attr = name.partition(":")
    return getattr(importlib.import_module(module_name), attr)


def _load_layout(name: str | None) -> LayoutFn:
    layout: LayoutFn = _load(name) if name else app_layout
    return layout


def _load_clean(name: str | None) -> CleanFn:
    if name == "none":
        return lambda text, _language: text
    clean: CleanFn = _load(name) if name else clean_text
    return clean


# ---------------------------------------------------------------- preprocessing variants


def _upscale(image: Image.Image) -> Image.Image:
    short = min(image.size)
    if short >= UPSCALE_MIN_SHORT_SIDE_PX:
        return image
    scale = UPSCALE_MIN_SHORT_SIDE_PX / short
    return image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)


PREPROCESSORS: dict[str, Callable[[Image.Image], Image.Image]] = {
    "none": lambda image: image,
    "upscale": _upscale,
    "gray": lambda image: ImageOps.grayscale(image).convert("RGB"),
    "contrast": lambda image: ImageOps.autocontrast(image, cutoff=1),
    "denoise": lambda image: image.filter(ImageFilter.MedianFilter(3)),
    "sharpen": lambda image: image.filter(ImageFilter.UnsharpMask(radius=2, percent=80, threshold=2)),
}


def _preprocess(image: Image.Image, steps: list[str]) -> tuple[Image.Image, float]:
    """Applies the steps; returns the image and the scale factor (to map boxes back to the original)."""
    out = image
    for step in steps:
        out = PREPROCESSORS[step](out)
    return out, out.width / image.width


# ---------------------------------------------------------------- test sets


@dataclass(frozen=True, slots=True)
class Sample:
    id: str
    language: str
    path: Path
    headline: str
    subheadline: str
    ui: tuple[str, ...] = ()
    drawn: tuple[dict[str, Any], ...] = ()  # synthetic only: drawn lines with role and box
    brand: str | None = None  # real only: the app's brand words, as the worker knows them for an app source


def _synthetic_samples(images_dir: Path | None) -> list[Sample]:
    from tests.ocr_testset.generate import LAYOUT_FILE, generate  # needs Pillow + fonts

    out_dir = images_dir or Path(tempfile.mkdtemp(prefix="ocr-synthetic-"))
    if not (out_dir / LAYOUT_FILE).is_file():
        result = generate(out_dir)
        if result.skipped:
            logger.warning("Skipped (no libraqm): %s", ", ".join(result.skipped))
    layout = {item["id"]: item for item in json.loads((out_dir / LAYOUT_FILE).read_text("utf-8"))["images"]}
    from tests.ocr_testset.cases import load_cases

    samples = []
    for case in load_cases():
        if case.id not in layout:
            continue
        samples.append(
            Sample(
                id=case.id,
                language=case.language,
                path=out_dir / layout[case.id]["file"],
                headline=case.headline,
                subheadline=case.subheadline,
                ui=case.ui_strings,
                drawn=tuple(layout[case.id]["lines"]),
            )
        )
    return samples


def _brand(item: dict[str, Any]) -> str:
    """Brand words for the layout split: the brand part of the title, plus the package name on Google Play."""
    package = item["appId"] if item["store"] == "play" else ""
    return brand_words(item["app"], package or None)


def _real_samples(cache_dir: Path, download: bool = True) -> list[Sample]:
    import httpx  # only the real set downloads

    manifest = json.loads(REAL_MANIFEST.read_text("utf-8"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    with httpx.Client(timeout=DOWNLOAD_TIMEOUT_SECONDS, follow_redirects=False) as client:
        for item in manifest["screenshots"]:
            path = cache_dir / f"{item['id']}.img"
            if download and not path.is_file():
                try:
                    response = client.get(item["url"])
                    response.raise_for_status()
                except httpx.HTTPError as exc:  # store listings change; one dead URL must not stop the run
                    logger.warning("Skipped %s: %s", item["id"], exc)
                    continue
                path.write_bytes(response.content)
            samples.append(
                Sample(
                    id=item["id"],
                    language=item["language"],
                    path=path,
                    headline=item["headline"],
                    subheadline=item.get("subheadline", ""),
                    brand=_brand(item),
                )
            )
    return samples


# ---------------------------------------------------------------- run


@dataclass(slots=True)
class ImageResult:
    id: str
    language: str
    width: int
    height: int
    seconds: float
    expected_headline: str
    headline: str
    expected_subheadline: str
    subheadline: str
    ui: list[str]
    oracle_headline: str | None
    lines: list[dict[str, Any]] = field(default_factory=list)
    stages: dict[str, float] = field(default_factory=dict)  # engine-reported seconds per stage (det, rec), if any


def _box_overlap(inner: Sequence[int], outer: Sequence[int]) -> float:
    ix = max(0, min(inner[0] + inner[2], outer[0] + outer[2]) - max(inner[0], outer[0]))
    iy = max(0, min(inner[1] + inner[3], outer[1] + outer[3]) - max(inner[1], outer[1]))
    area = max(inner[2] * inner[3], 1)
    return ix * iy / area


def _oracle_headline(lines: Sequence[LayoutLine], drawn: Sequence[dict[str, Any]], rtl: bool) -> str:
    """OCR text that lies on the drawn headline lines: engine accuracy without layout-split errors."""
    parts = []
    for gold in (item for item in drawn if item["role"] == "headline"):
        hits = [line for line in lines if _box_overlap(line.box, gold["box"]) >= OVERLAP_FOR_ORACLE]
        hits.sort(key=lambda line: -line.box[0] if rtl else line.box[0])
        parts.extend(line.text for line in hits)
    return " ".join(parts)


def _peak_rss_mib() -> float:
    try:
        import resource  # Unix only; the benchmark is meant for the Linux worker image
    except ImportError:
        return float("nan")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / KIB_PER_MIB  # Linux reports KiB


def _open(path: Path) -> Image.Image:
    with Image.open(io.BytesIO(path.read_bytes())) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _score(
    sample: Sample,
    lines: list[LayoutLine],
    size: tuple[int, int],
    seconds: float,
    layout: LayoutFn,
    stages: dict[str, float],
    clean: CleanFn,
) -> ImageResult:
    rtl = sample.language in RTL_LANGUAGES
    lines = [LayoutLine(clean(line.text, sample.language), line.confidence, line.box) for line in lines]
    split = layout(lines, size[0], size[1], rtl, sample.brand)
    return ImageResult(
        id=sample.id,
        language=sample.language,
        width=size[0],
        height=size[1],
        seconds=seconds,
        expected_headline=sample.headline,
        headline=split.headline,
        expected_subheadline=sample.subheadline,
        subheadline=split.subheadline,
        ui=list(split.ui),
        oracle_headline=_oracle_headline(lines, sample.drawn, rtl) if sample.drawn else None,
        lines=[{**asdict(line), "role": split.roles[index]} for index, line in enumerate(lines)],
        stages=stages,
    )


def _read_one(
    sample: Sample, engine: OcrEngine, layout: LayoutFn, clean: CleanFn, steps: list[str], keep_stages: bool
) -> ImageResult:
    original = _open(sample.path)
    started = time.perf_counter()
    prepared, scale = _preprocess(original, steps)
    raw = engine.read(prepared)
    seconds = time.perf_counter() - started
    lines = [
        LayoutLine(
            text=line.text,
            confidence=float(line.confidence),
            box=tuple(round(v / scale) for v in line.box),  # type: ignore[arg-type]  # always 4 ints
        )
        for line in raw
    ]
    stages = dict(getattr(engine, "last_stage_seconds", None) or {}) if keep_stages else {}
    result = _score(sample, lines, original.size, seconds, layout, stages, clean)
    logger.info("%-24s %5.2f s  headline=%r", sample.id, seconds, result.headline)
    return result


def run(
    samples: list[Sample],
    factory: EngineFactory,
    layout: LayoutFn,
    clean: CleanFn,
    steps: list[str],
    languages: set[str] | None,
    parallel: int = 1,
) -> tuple[list[ImageResult], dict[str, float]]:
    """parallel > 1 reads that many images at once through one shared engine per language (the way a worker job
    could use a small thread pool); the wall time of the first 10 images is then the latency that counts."""
    selected = [sample for sample in samples if not languages or sample.language in languages]
    engines: dict[str, OcrEngine] = {}
    timings: dict[str, float] = {}
    for sample in selected:  # load and warm every engine first, so loading never counts as latency
        if sample.language in engines:
            continue
        started = time.perf_counter()
        engines[sample.language] = factory(sample.language)
        load_seconds = time.perf_counter() - started
        timings.setdefault("cold_load_seconds", load_seconds)
        warm_image, _ = _preprocess(_open(sample.path), steps)
        started = time.perf_counter()
        engines[sample.language].read(warm_image)  # first call allocates buffers; keep it out of the latency
        timings.setdefault("first_call_seconds", time.perf_counter() - started)
        logger.info("Loaded engine for %s in %.1f s", sample.language, load_seconds)

    def read(sample: Sample) -> ImageResult:
        return _read_one(sample, engines[sample.language], layout, clean, steps, keep_stages=parallel == 1)

    started = time.perf_counter()
    if parallel == 1:
        first = [read(sample) for sample in selected[:LATENCY_SAMPLE]]
    else:
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            first = list(pool.map(read, selected[:LATENCY_SAMPLE]))
    timings["wall_first_10_seconds"] = time.perf_counter() - started
    results = first + [read(sample) for sample in selected[LATENCY_SAMPLE:]]
    timings["peak_rss_mib"] = _peak_rss_mib()
    return results, timings


def rescore(
    samples: list[Sample], saved: Path, layout: LayoutFn, clean: CleanFn, languages: set[str] | None
) -> tuple[list[ImageResult], dict[str, float]]:
    """Layout split + scoring on the OCR lines of an earlier --json run (OCR seconds are the saved ones)."""
    payload = json.loads(saved.read_text("utf-8"))
    by_id = {image["id"]: image for image in payload["images"]}
    results = []
    for sample in samples:
        image = by_id.get(sample.id)
        if image is None or (languages and sample.language not in languages):
            continue
        lines = [LayoutLine(line["text"], line["confidence"], tuple(line["box"])) for line in image["lines"]]
        if "width" in image:
            size = (image["width"], image["height"])
        else:  # results saved before width and height were recorded
            with Image.open(sample.path) as opened:
                size = opened.size
        results.append(_score(sample, lines, size, image["seconds"], layout, image.get("stages", {}), clean))
    return results, dict(payload["timings"])


def summarize(results: list[ImageResult], timings: dict[str, float], ui_expected: dict[str, tuple[str, ...]]) -> str:
    def block(rows: list[ImageResult]) -> dict[str, str]:
        headline, oracle, sub = TextScore(), TextScore(), TextScore()
        caption, ui = WordRecall(), WordRecall()
        for row in rows:
            headline.add(row.expected_headline, row.headline)
            sub.add(row.expected_subheadline, row.subheadline)
            if row.oracle_headline is not None and row.expected_headline:
                oracle.add(row.expected_headline, row.oracle_headline)
            caption.add(f"{row.expected_headline} {row.expected_subheadline}", f"{row.headline} {row.subheadline}")
            if ui_expected.get(row.id):
                ui.add(" ".join(ui_expected[row.id]), row.ui)
        return {
            "n": str(len(rows)),
            "headline exact": f"{headline.exact_match * 100:.1f}%",
            "headline char acc": f"{headline.char_accuracy * 100:.1f}%",
            "oracle headline char acc": f"{oracle.char_accuracy * 100:.1f}%" if oracle.pairs else "-",
            "sub char acc": f"{sub.char_accuracy * 100:.1f}%",
            "caption word recall": f"{caption.recall * 100:.1f}%",
            "ui word recall": f"{ui.recall * 100:.1f}%" if ui.expected else "-",
        }

    by_language: dict[str, list[ImageResult]] = defaultdict(list)
    for row in results:
        by_language[row.language].append(row)
    table = [{"group": "ALL", **block(results)}]
    table.extend({"group": language, **block(rows)} for language, rows in sorted(by_language.items()))
    headers = list(table[0])
    widths = {key: max(len(key), *(len(row[key]) for row in table)) for key in headers}
    lines = [" | ".join(key.ljust(widths[key]) for key in headers)]
    lines.append("-|-".join("-" * widths[key] for key in headers))
    lines.extend(" | ".join(row[key].ljust(widths[key]) for key in headers) for row in table)
    seconds = [row.seconds for row in results]
    sample = seconds[:LATENCY_SAMPLE]
    lines.append("")
    lines.append(
        f"warm latency per image: mean {statistics.mean(seconds):.2f} s, median {statistics.median(seconds):.2f} s, "
        f"max {max(seconds):.2f} s; first {len(sample)} images: {sum(sample):.1f} s"
    )
    if "wall_first_10_seconds" in timings:
        lines.append(f"wall time, first {len(sample)} images: {timings['wall_first_10_seconds']:.1f} s")
    lines.append(
        f"cold load: {timings.get('cold_load_seconds', 0):.1f} s, "
        f"first call: {timings.get('first_call_seconds', 0):.1f} s, "
        f"peak RSS: {timings['peak_rss_mib']:.0f} MiB"
    )
    stages = [row.stages for row in results if row.stages]
    if stages:
        means = {name: statistics.mean(stage.get(name, 0.0) for stage in stages) for name in stages[0]}
        lines.append("engine stages, mean per image: " + ", ".join(f"{k} {v:.2f} s" for k, v in means.items()))
    misses = [row for row in results if normalize_text(row.expected_headline) != normalize_text(row.headline)]
    if misses:
        lines.append("")
        lines.append("headline misses:")
        lines.extend(f"  {row.id}: expected {row.expected_headline!r} got {row.headline!r}" for row in misses)
    return "\n".join(lines) + "\n"


def _factory(name: str, options: EngineOptions) -> EngineFactory:
    """ "app" is the worker's engine (its settings are constants in app/ocr/rapid.py; --det-limit-side, --rec-batch
    and --max-side do not apply to it, OCR_THREADS sets its threads)."""
    return app_engine if name == "app" else engine_factory(name, options)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", choices=("synthetic", "real"), required=True)
    parser.add_argument("--engine", help='"app", a preset or module:factory (required unless --rescore)')
    parser.add_argument("--rescore", type=Path, help="re-run layout + scoring on the lines of an earlier --json")
    parser.add_argument("--layout", help="module:function replacing the reference layout split")
    parser.add_argument("--clean", help='module:function(text, language) replacing the reference clean-up, or "none"')
    parser.add_argument("--preprocess", default="none", help=f"comma list of {', '.join(PREPROCESSORS)}")
    parser.add_argument("--images-dir", type=Path, help="synthetic: reuse (or create) generated images here")
    parser.add_argument("--cache-dir", type=Path, default=Path(tempfile.gettempdir()) / "ocr-real")
    parser.add_argument("--language", action="append", help="only these languages (repeatable)")
    parser.add_argument("--limit", type=int, help="only the first N images")
    parser.add_argument("--det-limit-side", type=int, default=DEFAULT_DET_LIMIT_SIDE_PX)
    parser.add_argument("--det-limit-type", choices=("max", "min"), default=DEFAULT_DET_LIMIT_TYPE)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE_PX, help="rapid: whole-image cap")
    parser.add_argument("--rec-batch", type=int, default=DEFAULT_REC_BATCH)
    parser.add_argument("--parallel", type=int, default=1, help="images read at once through one shared engine")
    parser.add_argument("--paddle-mkldnn", action="store_true", help="turn on oneDNN for the paddle presets")
    parser.add_argument("--rec", help="force one recognition model (preset-specific name)")
    parser.add_argument("--json", type=Path, help="write per-image results (with every OCR line) to this file")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    steps = [step.strip() for step in args.preprocess.split(",") if step.strip() and step.strip() != "none"]
    unknown = [step for step in steps if step not in PREPROCESSORS]
    if unknown:
        parser.error(f"unknown preprocessing step(s): {', '.join(unknown)}")
    if not args.engine and not args.rescore:
        parser.error("--engine or --rescore is required")
    options = EngineOptions(
        det_limit_side=args.det_limit_side,
        det_limit_type=args.det_limit_type,
        threads=args.threads,
        rec_override=args.rec,
        paddle_mkldnn=args.paddle_mkldnn,
        max_side=args.max_side,
        rec_batch=args.rec_batch,
    )
    if args.set == "synthetic":
        samples = _synthetic_samples(args.images_dir)
    else:
        samples = _real_samples(args.cache_dir, download=not args.rescore)
    if args.limit:
        samples = samples[: args.limit]
    layout, clean, languages = _load_layout(args.layout), _load_clean(args.clean), set(args.language or [])
    if args.rescore:
        results, timings = rescore(samples, args.rescore, layout, clean, languages)
        engine = f"rescore of {args.rescore.name}"
    else:
        results, timings = run(samples, _factory(args.engine, options), layout, clean, steps, languages, args.parallel)
        engine = args.engine
    report = summarize(results, timings, {sample.id: sample.ui for sample in samples})
    sys.stdout.write(f"engine={engine} set={args.set} preprocess={args.preprocess} options={options}\n{report}")
    if args.json:
        payload = {
            "engine": engine,
            "options": asdict(options),
            "preprocess": steps,
            "timings": timings,
            "images": [asdict(r) for r in results],
        }
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
