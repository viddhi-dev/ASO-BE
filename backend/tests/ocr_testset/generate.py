"""Generates the synthetic OCR test set from expected.json into a folder (images are never committed).

Run inside the api or worker container, from /app:

    python -m tests.ocr_testset.generate --out /tmp/ocr-synthetic

Writes one PNG/JPEG per case plus layout.json (the drawn box and role of every text line, for layout tests).
Arabic and Hindi cases need Pillow with libraqm (FriBiDi installed); without it they are skipped and listed.
"""

import argparse
import json
import logging
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from tests.ocr_testset.cases import Case, load_cases
from tests.ocr_testset.render import needs_raqm, raqm_available, render_case, save

LAYOUT_FILE = "layout.json"

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GeneratedImage:
    case: Case
    path: Path


@dataclass(frozen=True, slots=True)
class GenerationResult:
    images: list[GeneratedImage]
    skipped: list[str]  # case ids that need libraqm when it is missing


def generate(out_dir: Path, ids: Iterable[str] | None = None) -> GenerationResult:
    """Renders the selected cases (all by default) into out_dir and writes layout.json next to them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(ids) if ids is not None else None
    can_shape = raqm_available()
    images: list[GeneratedImage] = []
    skipped: list[str] = []
    layout: list[dict[str, object]] = []
    for case in load_cases():
        if wanted is not None and case.id not in wanted:
            continue
        if needs_raqm(case) and not can_shape:
            skipped.append(case.id)
            continue
        rendered = render_case(case)
        path = save(rendered, case, out_dir)
        images.append(GeneratedImage(case=case, path=path))
        layout.append(
            {
                "id": case.id,
                "file": path.name,
                "width": case.width,
                "height": case.height,
                "headlinePx": rendered.headline_px,
                "frame": list(rendered.frame),
                "lines": [
                    {"role": line.role, "text": line.text, "box": list(line.box), "fontPx": line.font_px}
                    for line in rendered.lines
                ],
            }
        )
    (out_dir / LAYOUT_FILE).write_text(json.dumps({"images": layout}, ensure_ascii=False, indent=1), encoding="utf-8")
    if skipped:
        logger.warning("libraqm not available: skipped %d complex-script cases: %s", len(skipped), ", ".join(skipped))
    return GenerationResult(images=images, skipped=skipped)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="folder to write the images into")
    parser.add_argument("--id", action="append", dest="ids", help="only this case id (repeatable)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = generate(args.out, args.ids)
    logger.info("Wrote %d images to %s", len(result.images), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
