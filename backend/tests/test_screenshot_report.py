"""Report building from OCR results (pure): keyword tables over captions only, targets per screenshot,
stats and every warning, plus the engine's analyze_texts() entry point."""

import pytest

from app.engine import analyze_texts
from app.ocr.layout import LayoutLine, ScreenshotText
from app.schemas.apps import AppSummary
from app.screenshots.report import ScreenshotOutcome, build_report

FAILED_MESSAGE = "The store answered HTTP 404 for this image"


def _text(headline: str, subheadline: str = "", ui: tuple[str, ...] = (), confidence: float = 0.95) -> ScreenshotText:
    lines = [LayoutLine(headline, confidence, (0, 0, 100, 40), "headline")] if headline else []
    if subheadline:
        lines.append(LayoutLine(subheadline, confidence, (0, 50, 100, 20), "subheadline"))
    lines += [LayoutLine(item, 0.9, (0, 500, 50, 10), "ui") for item in ui]
    return ScreenshotText(
        headline=headline,
        subheadline=subheadline,
        caption=f"{headline} {subheadline}".strip(),
        ui_text=list(ui),
        lines=lines,
        confidence=confidence if headline or subheadline else None,
    )


def _done(index: int, text: ScreenshotText) -> ScreenshotOutcome:
    return ScreenshotOutcome(index, None, f"upload-{index}", 1242, 2208, text)


def _failed(index: int) -> ScreenshotOutcome:
    return ScreenshotOutcome(
        index,
        "https://is1-ssl.mzstatic.com/x.png",
        None,
        error_code="DOWNLOAD_FAILED",
        error_message=FAILED_MESSAGE,
    )


# --- analyze_texts ---------------------------------------------------------------------------------------


def test_analyze_texts_counts_per_named_text() -> None:
    result = analyze_texts(
        {"screenshot1": "Sleep better\nSleep sounds", "screenshot2": "Better sleep tonight", "screenshot3": "  "},
        language="en",
        target_keywords=["sleep sounds", "meditation"],
    )

    one = {row.phrase: row for row in result.keywords.one}
    assert one["sleep"].count == 3
    assert one["sleep"].fields == {"screenshot1": 2, "screenshot2": 1}
    assert result.stats.total_words == 7
    assert result.stats.sentences == 3  # the line break ends a sentence
    # "better" is an English stop word, and no phrase runs across the line break ("better sleep" in text 1).
    assert {row.phrase for row in result.keywords.two} == {"sleep sounds", "sleep tonight"}
    targets = {target.keyword: target for target in result.targets}
    assert targets["sleep sounds"].fields == {"screenshot1": 1}
    assert targets["meditation"].count == 0


def test_analyze_texts_rejects_unsupported_languages() -> None:
    with pytest.raises(ValueError, match="Unsupported language"):
        analyze_texts({"a": "x"}, language="ja")


# --- report ----------------------------------------------------------------------------------------------


def test_report_counts_captions_only_and_finds_targets() -> None:
    report = build_report(
        [
            _done(2, _text("Meditate daily", "Calm your mind", ui=("Sleep Sleep Sleep",))),
            _done(1, _text("Sleep better", "Sleep sounds for every night")),
            _failed(3),
            _done(4, _text("", ui=("Settings",))),
            _done(5, _text("Breathing exercises", confidence=0.72)),
        ],
        source="upload",
        language="en",
        target_keywords=["sleep sounds", "breathing", "anxiety"],
    )

    assert [shot.index for shot in report.screenshots] == [1, 2, 3, 4, 5]
    one = {row.phrase: row for row in report.keywords.one}
    assert one["sleep"].count == 2  # UI text ("Sleep Sleep Sleep") is not counted
    assert one["sleep"].fields == {"screenshot1": 2}
    stats = report.stats
    assert (stats.screenshots, stats.processed, stats.failed, stats.with_caption) == (5, 4, 1, 3)
    assert stats.caption_words == 14  # 5 + 7 + 2 caption words; UI text not counted
    assert stats.average_confidence == round((0.95 + 0.95 + 0.72) / 3, 2)
    targets = {target.keyword: target for target in report.targets}
    assert targets["sleep sounds"].model_dump() == {
        "keyword": "sleep sounds",
        "count": 1,
        "screenshots": [1],
        "status": "found",
    }
    assert targets["breathing"].screenshots == [5]
    assert targets["anxiety"].status == "missing"
    assert targets["anxiety"].screenshots == []

    codes = [(warning.code, warning.severity, warning.screenshot, warning.keyword) for warning in report.warnings]
    assert codes == [
        ("SCREENSHOT_FAILED", "high", 3, None),
        ("TARGET_MISSING", "high", None, "anxiety"),
        ("SCREENSHOT_NO_TEXT", "medium", 4, None),
        ("TARGET_NOT_IN_FIRST_THREE", "medium", None, "breathing"),
        ("LOW_CONFIDENCE", "low", 5, None),
    ]


def test_failed_screenshot_result_shape() -> None:
    report = build_report([_failed(1), _done(2, _text("Calm"))], source="app", language="en")

    failed = report.screenshots[0].model_dump(by_alias=True)
    assert failed == {
        "index": 1,
        "status": "failed",
        "error": {"code": "DOWNLOAD_FAILED", "message": FAILED_MESSAGE},
        "sourceUrl": "https://is1-ssl.mzstatic.com/x.png",
        "uploadId": None,
        "width": 0,
        "height": 0,
        "headline": "",
        "subheadline": "",
        "caption": "",
        "uiText": [],
        "lines": [],
        "confidence": None,
        "textSource": "ocr",
        "captionScore": None,  # failed screenshots are not scored
    }
    done = report.screenshots[1].model_dump(by_alias=True)
    assert "error" not in done  # optional keys are left out, never null
    score = done["captionScore"]
    assert score["checkedMax"] == 75  # no target keywords: the keyword item is not checked
    assert [item["status"] for item in score["items"]][::3] == ["pass", "notChecked"]
    assert done["lines"][0] == {"text": "Calm", "confidence": 0.95, "box": (0, 0, 100, 40), "role": "headline"}


def test_warning_messages() -> None:
    report = build_report(
        [_failed(1), _done(2, _text("")), _done(3, _text("Calm", confidence=0.5)), _done(4, _text("Focus music"))],
        source="upload",
        language="en",
        target_keywords=["focus", "sleep"],
    )
    messages = {warning.code: warning.message for warning in report.warnings}

    assert messages["SCREENSHOT_FAILED"] == f"Screenshot 1 could not be read: {FAILED_MESSAGE}"
    assert messages["SCREENSHOT_NO_TEXT"] == "Screenshot 2 has no caption text: this screenshot carries no keyword."
    assert messages["LOW_CONFIDENCE"] == "Screenshot 3 caption was read with 50% confidence: check the text by eye."
    assert "reported" in messages["TARGET_MISSING"]
    assert "confirmed" not in " ".join(messages.values())
    assert messages["TARGET_NOT_IN_FIRST_THREE"] == (
        'Target keyword "focus" is only in screenshot 4. The first three screenshots show in search results, '
        "so put it in one of them."
    )
    dumped = [warning.model_dump(by_alias=True) for warning in report.warnings]
    assert all(None not in item.values() for item in dumped)  # optional keys left out, never null


def _placement_message(outcomes: list[ScreenshotOutcome], store: str | None) -> str:
    app = None
    if store:
        app = AppSummary(
            store=store,  # type: ignore[arg-type]  # a StoreName literal from the parametrize list
            app_id="1",
            title="Calm",
            developer="Calm.com",
            icon_url="",
            rating=None,
            rating_count=None,
            url="",
        )
    report = build_report(
        outcomes, source="app" if app else "upload", language="en", target_keywords=["focus"], app=app
    )
    [warning] = [warning for warning in report.warnings if warning.code == "TARGET_NOT_IN_FIRST_THREE"]
    return warning.message


def _sized(index: int, headline: str, size: tuple[int, int]) -> ScreenshotOutcome:
    return ScreenshotOutcome(index, None, f"upload-{index}", size[0], size[1], _text(headline))


@pytest.mark.parametrize(
    ("store", "expected"),
    [
        (None, "The first three screenshots show in search results, so put it in one of them."),
        ("appStore", "The first three screenshots show in search results, so put it in one of them."),
        ("play", "The first three screenshots are the ones people see first on the Google Play listing"),
    ],
)
def test_placement_advice_depends_on_the_store(store: str | None, expected: str) -> None:
    portrait = (1242, 2688)
    outcomes = [_sized(1, "Calm", portrait), _sized(2, "Sleep", portrait), _sized(4, "Focus music", portrait)]

    message = _placement_message(outcomes, store)

    assert message.startswith('Target keyword "focus" is only in screenshot 4. ')
    assert expected in message


@pytest.mark.parametrize("store", [None, "appStore", "play"])
def test_landscape_sets_count_only_the_first_screenshot(store: str | None) -> None:
    landscape = (2732, 2048)
    # Screenshot 1 failed (no size): the orientation comes from the first screenshot with a size.
    outcomes = [_failed(1), _sized(2, "Focus music", landscape), _sized(3, "Calm", landscape)]

    message = _placement_message(outcomes, store)

    assert message.startswith('Target keyword "focus" is only in screenshot 2. Landscape screenshots show one at a')
    assert message.endswith("so put it in screenshot 1.")


def test_target_in_the_first_three_has_no_placement_warning() -> None:
    report = build_report(
        [_done(1, _text("Calm")), _done(4, _text("Calm sleep"))],
        source="upload",
        language="en",
        target_keywords=["calm"],
    )

    assert report.targets[0].screenshots == [1, 4]
    assert report.warnings == []


def test_target_on_several_late_screenshots_lists_them() -> None:
    outcomes = [_done(index, _text("Focus" if index > 3 else "Other")) for index in range(1, 7)]

    report = build_report(outcomes, source="upload", language="en", target_keywords=["focus"])

    [warning] = report.warnings
    assert warning.message.startswith('Target keyword "focus" is only in screenshot 4, 5 and 6.')


def test_report_without_any_caption() -> None:
    report = build_report([_done(1, _text(""))], source="upload", language="en", target_keywords=["calm"])

    assert report.stats.caption_words == 0
    assert report.stats.average_confidence is None
    assert report.keywords.one == []
    assert report.targets[0].status == "missing"
