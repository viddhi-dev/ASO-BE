"""Build the ScreenshotReport from each screenshot's OCR result (plan section 20). Pure: no I/O.

Keyword tables and targets count caption text only (headline + subheadline): UI text is the app's own
screen, not marketing copy. Each caption is one named text ("screenshot1".."screenshot10") for the Phase 1
engine, so the per-phrase "fields" counts say which screenshot holds a phrase.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Literal

from app.engine import analyze_texts
from app.fetchers.base import Device, StoreName
from app.ocr.layout import ScreenshotText
from app.schemas.apps import AppSummary
from app.schemas.keyword_density import KeywordTables
from app.schemas.screenshots import (
    CompetitorScreenshotReport,
    CompetitorScreenshots,
    JobError,
    ScreenshotLine,
    ScreenshotReport,
    ScreenshotResult,
    ScreenshotStats,
    ScreenshotTarget,
)
from app.screenshots.caption_score import CaptionInput, caption_score
from app.screenshots.warnings import screenshot_warnings

AVERAGE_CONFIDENCE_DECIMALS = 2
FIELD_PREFIX = "screenshot"


@dataclass(frozen=True, slots=True)
class ScreenshotOutcome:
    """What the worker learned about one screenshot: its text, or why it failed."""

    index: int  # 1-based
    source_url: str | None
    upload_id: str | None
    width: int = 0
    height: int = 0
    text: ScreenshotText | None = None
    error_code: str | None = None
    error_message: str | None = None
    text_source: Literal["ocr", "ai"] = "ocr"


def field_name(index: int) -> str:
    return f"{FIELD_PREFIX}{index}"


def _index_of(field: str) -> int:
    return int(field.removeprefix(FIELD_PREFIX))


def _result(outcome: ScreenshotOutcome) -> ScreenshotResult:
    text = outcome.text
    error = None
    if text is None:
        error = JobError(code=outcome.error_code or "OCR_FAILED", message=outcome.error_message or "Unknown error")
    return ScreenshotResult(
        index=outcome.index,
        status="done" if text is not None else "failed",
        error=error,
        source_url=outcome.source_url,
        upload_id=outcome.upload_id,
        width=outcome.width,
        height=outcome.height,
        headline=text.headline if text else "",
        subheadline=text.subheadline if text else "",
        caption=text.caption if text else "",
        ui_text=list(text.ui_text) if text else [],
        lines=[
            ScreenshotLine(text=line.text, confidence=line.confidence, box=line.box, role=line.role)
            for line in (text.lines if text else [])
        ],
        confidence=text.confidence if text else None,
        text_source=outcome.text_source,
    )


def _with_caption_scores(
    results: list[ScreenshotResult], targets: Sequence[ScreenshotTarget]
) -> list[ScreenshotResult]:
    found_in = {index for target in targets for index in target.screenshots}
    scored: list[ScreenshotResult] = []
    for result in results:
        if result.status != "done":
            scored.append(result)
            continue
        score = caption_score(
            CaptionInput(
                headline=result.headline,
                lines=result.lines,
                width=result.width,
                height=result.height,
                has_targets=bool(targets),
                target_found=result.index in found_in,
            )
        )
        scored.append(result.model_copy(update={"caption_score": score}))
    return scored


def _caption_texts(outcomes: Sequence[ScreenshotOutcome]) -> dict[str, str]:
    # A line break between headline and subheadline ends a sentence, so no phrase spans the two.
    return {
        field_name(outcome.index): "\n".join(part for part in (outcome.text.headline, outcome.text.subheadline) if part)
        for outcome in outcomes
        if outcome.text is not None and outcome.text.caption
    }


@dataclass(frozen=True, slots=True)
class CompetitorOutcomes:
    rank: int
    app: AppSummary
    outcomes: Sequence[ScreenshotOutcome]  # indexes 1..3 within the app


def build_competitor_report(
    groups: Sequence[CompetitorOutcomes],
    *,
    keyword: str,
    store: StoreName,
    device: Device,
    country: str,
    language: str,
    skipped: int,
) -> CompetitorScreenshotReport:
    """Plan section 22.6: each app's first screenshots with caption scores (the keyword is the target), and the
    caption phrases over all apps with per-app counts ("app1".. in list order)."""
    competitors: list[CompetitorScreenshots] = []
    per_app_text: dict[str, str] = {}
    for position, group in enumerate(groups, start=1):
        results = [_result(outcome) for outcome in sorted(group.outcomes, key=lambda item: item.index)]
        captions = _caption_texts(group.outcomes)
        analysis = analyze_texts(captions, language=language, target_keywords=[keyword])
        targets = [
            ScreenshotTarget(
                keyword=target.keyword,
                count=target.count,
                screenshots=sorted(_index_of(field) for field in target.fields),
                status="found" if target.count else "missing",
            )
            for target in analysis.targets
        ]
        competitors.append(
            CompetitorScreenshots(rank=group.rank, app=group.app, screenshots=_with_caption_scores(results, targets))
        )
        if captions:
            per_app_text[f"app{position}"] = "\n".join(captions[name] for name in sorted(captions, key=_index_of))
    tables = analyze_texts(per_app_text, language=language)
    return CompetitorScreenshotReport(
        source="competitors",
        keyword=keyword,
        store=store,
        device=device,
        country=country,
        language=language,
        competitors=competitors,
        skipped=skipped,
        keywords=KeywordTables.model_validate(tables.keywords, from_attributes=True),
    )


def build_report(
    outcomes: Sequence[ScreenshotOutcome],
    *,
    source: Literal["upload", "app"],
    language: str,
    target_keywords: Sequence[str] = (),
    app: AppSummary | None = None,
    device: Device | None = None,
    country: str | None = None,
) -> ScreenshotReport:
    results = [_result(outcome) for outcome in sorted(outcomes, key=lambda item: item.index)]
    analysis = analyze_texts(_caption_texts(outcomes), language=language, target_keywords=target_keywords)
    targets = [
        ScreenshotTarget(
            keyword=target.keyword,
            count=target.count,
            screenshots=sorted(_index_of(field) for field in target.fields),
            status="found" if target.count else "missing",
        )
        for target in analysis.targets
    ]
    results = _with_caption_scores(results, targets)
    caption_scores = [result.caption_score.total for result in results if result.caption_score is not None]
    confidences = [result.confidence for result in results if result.confidence is not None]
    stats = ScreenshotStats(
        screenshots=len(results),
        processed=sum(1 for result in results if result.status == "done"),
        failed=sum(1 for result in results if result.status == "failed"),
        with_caption=sum(1 for result in results if result.caption),
        caption_words=analysis.stats.total_words,
        average_confidence=round(fmean(confidences), AVERAGE_CONFIDENCE_DECIMALS) if confidences else None,
        average_caption_score=round(fmean(caption_scores)) if caption_scores else None,
    )
    return ScreenshotReport(
        source=source,
        app=app,
        device=device,
        country=country,
        language=language,
        screenshots=results,
        stats=stats,
        keywords=KeywordTables.model_validate(analysis.keywords, from_attributes=True),
        targets=targets,
        warnings=screenshot_warnings(results, targets, store=app.store if app else None),
    )
