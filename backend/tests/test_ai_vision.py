"""AI vision fallback in the screenshot job (plan section 22.3) and the caption score (section 22.4)."""

from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.ai.base import AIError, AIRequest
from app.ai.fake import FAKE_HEADLINE, FAKE_SUBHEADLINE, FakeProvider
from app.ai.service import AIService
from app.ocr.fake import FakeOcrEngine
from app.ocr.layout import LayoutLine, ScreenshotText
from app.schemas.screenshots import ScreenshotLine
from app.screenshots.caption_score import CaptionInput, caption_score, headline_char_width_ratio
from app.storage.images import clean_image
from app.storage.objects import upload_key
from app.workers.screenshot_job import JobContext, apply_ai_text, run_screenshot_job
from tests.fakes import FakeKeyValueRedis, MemoryStorage
from tests.images import image_bytes
from tests.test_screenshot_job import _finished, _job, _store_upload, _upload_input


class FailingProvider:
    name = "failing"

    def __init__(self) -> None:
        self.calls = 0

    async def generate_json(self, request: AIRequest) -> dict[str, Any]:
        self.calls += 1
        raise AIError("provider down")

    async def aclose(self) -> None:
        return None


async def _blank_upload(sessionmaker: async_sessionmaker[AsyncSession], storage: MemoryStorage, width: int) -> str:
    """A flat grey screenshot: the fake OCR engine reads no text on it, so it is a weak screenshot."""
    import uuid

    from app.screenshots.repository import add_screenshot

    clean = clean_image(image_bytes((width, 1200), mode="L", color=128))
    upload_id = uuid.uuid4()
    key = upload_key(str(upload_id), clean.extension)
    await storage.put(key, clean.data, content_type=clean.content_type)
    async with sessionmaker() as session:
        await add_screenshot(
            session,
            screenshot_id=upload_id,
            source="upload",
            storage_key=key,
            content_type=clean.content_type,
            width=clean.width,
            height=clean.height,
            size_bytes=len(clean.data),
        )
    return str(upload_id)


def _context(
    sessionmaker: async_sessionmaker[AsyncSession], storage: MemoryStorage, provider: Any, max_per_job: int = 3
) -> JobContext:
    from tests.test_screenshot_job import FakeDownloader

    return JobContext(
        sessionmaker=sessionmaker,
        storage=storage,
        downloader=FakeDownloader({}),
        engine_for=lambda language: FakeOcrEngine(),
        ai=AIService(provider, FakeKeyValueRedis(), max_calls_per_day=100),  # type: ignore[arg-type]
        ai_vision_max=max_per_job,
    )


async def test_weak_screenshots_are_reread_by_ai_up_to_the_cap(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage
) -> None:
    good = await _store_upload(db_sessionmaker, memory_storage, (600, 1200))
    blanks = [await _blank_upload(db_sessionmaker, memory_storage, 600 + index) for index in range(1, 3)]
    job_id = await _job(db_sessionmaker, _upload_input([good, *blanks]), 3)
    provider = FakeProvider()

    await run_screenshot_job(_context(db_sessionmaker, memory_storage, provider, max_per_job=1), job_id)

    _, report = await _finished(db_sessionmaker, job_id)
    assert report is not None
    first, second, third = report.screenshots
    assert first.text_source == "ocr"  # a strong OCR caption is never sent
    assert (second.text_source, second.headline, second.subheadline) == ("ai", FAKE_HEADLINE, FAKE_SUBHEADLINE)
    assert second.caption == f"{FAKE_HEADLINE}\n{FAKE_SUBHEADLINE}"
    assert second.confidence is None
    assert (third.text_source, third.headline) == ("ocr", "")  # over the per-job cap
    assert len(provider.calls) == 1
    sent = provider.calls[0].image
    assert sent is not None
    assert sent.mime_type == "image/jpeg"


async def test_an_ai_failure_keeps_the_ocr_result(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage
) -> None:
    blank = await _blank_upload(db_sessionmaker, memory_storage, 600)
    good = await _store_upload(db_sessionmaker, memory_storage, (600, 1200))
    job_id = await _job(db_sessionmaker, _upload_input([blank, good]), 2)
    provider = FailingProvider()

    await run_screenshot_job(_context(db_sessionmaker, memory_storage, provider), job_id)

    job, report = await _finished(db_sessionmaker, job_id)
    assert job.status == "done"
    assert report is not None
    assert [s.text_source for s in report.screenshots] == ["ocr", "ocr"]
    assert report.screenshots[0].headline == ""
    assert provider.calls == 1  # only the weak screenshot was sent; its failure kept the OCR result


async def test_ai_off_sends_nothing(
    db_sessionmaker: async_sessionmaker[AsyncSession], memory_storage: MemoryStorage
) -> None:
    blank = await _blank_upload(db_sessionmaker, memory_storage, 600)
    good = await _store_upload(db_sessionmaker, memory_storage, (601, 1200))
    job_id = await _job(db_sessionmaker, _upload_input([blank, good]), 2)

    await run_screenshot_job(_context(db_sessionmaker, memory_storage, None), job_id)

    _, report = await _finished(db_sessionmaker, job_id)
    assert report is not None
    assert {s.text_source for s in report.screenshots} == {"ocr"}


def test_apply_ai_text_changes_roles_only_where_the_text_matches() -> None:
    lines = [
        LayoutLine("Sleep beter", 0.6, (10, 10, 300, 40), "headline"),
        LayoutLine("tonight", 0.6, (10, 60, 200, 40), "headline"),
        LayoutLine("Relax now", 0.9, (10, 120, 150, 20), "subheadline"),
        LayoutLine("12 min", 0.9, (10, 500, 50, 10), "ui"),
    ]
    text = ScreenshotText("Sleep beter tonight", "Relax now", "Sleep beter tonight\nRelax now", ["12 min"], lines, 0.6)

    result = apply_ai_text(text, "Sleep better tonight", "Relax now")

    assert [line.role for line in result.lines] == ["ui", "headline", "subheadline", "ui"]
    assert result.headline == "Sleep better tonight"
    assert result.ui_text == ["Sleep beter", "12 min"]
    assert result.confidence is None


# --- caption score -------------------------------------------------------------------------------------------


def _lines(headline: str, char_width_px: float) -> list[ScreenshotLine]:
    width = round(len(headline.replace(" ", "")) * char_width_px)
    return [ScreenshotLine(text=headline, confidence=0.99, box=(10, 10, width, 60), role="headline")]


def _score(headline: str, *, char_width_px: float = 50, targets: bool = True, found: bool = True) -> dict[str, Any]:
    score = caption_score(
        CaptionInput(
            headline=headline,
            lines=_lines(headline, char_width_px) if headline else [],
            width=1000,
            height=2000,
            has_targets=targets,
            target_found=found,
        )
    )
    return {"total": score.total, **{item.id: (item.points, item.status) for item in score.items}}


def test_a_short_large_caption_with_a_keyword_scores_100() -> None:
    assert _score("Sleep better tonight", char_width_px=40) == {
        "total": 100,
        "hasCaption": (25, "pass"),
        "shortHeadline": (25, "pass"),
        "readableSize": (25, "pass"),
        "keyword": (25, "pass"),
    }


@pytest.mark.parametrize(("words", "points"), [(6, 25), (7, 15), (8, 15), (9, 5)])
def test_headline_length(words: int, points: int) -> None:
    assert _score(" ".join(["word"] * words))["shortHeadline"][0] == points


@pytest.mark.parametrize(("char_width_px", "points"), [(35, 25), (30, 15), (27, 15), (20, 5)])
def test_readable_size_against_the_reference_side(char_width_px: float, points: int) -> None:
    # Reference side: the short side of a 1000 x 2000 phone screenshot = 1000 px; 3.5% = 35 px, 2.7% = 27 px.
    assert _score("Sleep better", char_width_px=char_width_px)["readableSize"][0] == points


def test_without_targets_the_keyword_item_is_not_checked() -> None:
    result = _score("Sleep better", char_width_px=40, targets=False)
    assert result["keyword"] == (0, "notChecked")
    assert result["total"] == 100  # 75 of 75 checkable points


def test_no_caption_scores_zero() -> None:
    result = _score("", found=False)
    assert result["total"] == 0
    assert result["hasCaption"] == (0, "fail")


def test_char_width_ratio_ignores_spaces_and_ui_lines() -> None:
    lines = [
        ScreenshotLine(text="Big text", confidence=1, box=(0, 0, 350, 50), role="headline"),
        ScreenshotLine(text="tiny", confidence=1, box=(0, 0, 4000, 5), role="ui"),
    ]
    assert headline_char_width_ratio(lines, 1000, 2000) == pytest.approx(350 / 7 / 1000)
