"""ASO Text Score (app/engine/score.py) through analyze(): items, totals, notChecked items and fixes."""

import pytest

from app.engine import analyze
from app.engine.results import AsoScore, ScoreItem
from app.engine.score import full_description_points

FILLER = "Plan your day with simple lists and gentle reminders that keep you moving forward every single morning. "


def _score(store: str, fields: dict[str, str], targets: list[str]) -> AsoScore:
    result = analyze(mode="fields", language="en", store=store, fields=fields, target_keywords=targets)  # type: ignore[arg-type]
    assert result.score is not None
    return result.score


def _item(score: AsoScore, item_id: str) -> ScoreItem:
    return next(item for item in score.items if item.id == item_id)


def _description(keyword: str, mentions: int, words: int) -> str:
    """About `words` words with `keyword` `mentions` times. Filler words are unique: none reads as stuffing."""
    body = [f"word{index}" for index in range(words - mentions * len(keyword.split()))]
    step = max(len(body) // (mentions + 1), 1)
    for index in range(mentions):
        body.insert(step * (index + 1) + index, keyword)
    return " ".join(body)


# --- Google Play -------------------------------------------------------------------------------------------


def test_play_strong_listing_scores_high() -> None:
    fields = {
        "title": "Habit Tracker: Daily Routine Pro",
        "shortDescription": "Build good habits with a simple habit tracker, streaks, reminders and goal charts.",
        "fullDescription": _description("habit tracker", 4, 200) + " " + "x" * 2400,
    }
    score = _score("play", fields, ["habit tracker", "daily routine"])

    assert _item(score, "titleKeyword").status == "pass"
    assert _item(score, "shortDescriptionKeyword").status == "pass"
    assert _item(score, "secondaryKeywords").points == 15
    assert _item(score, "noStuffing").status == "pass"
    assert score.checked_max == 100
    assert score.total >= 80
    assert score.primary_keyword == "habit tracker"
    assert score.version == "2"


def test_play_missing_keyword_gives_high_priority_fixes() -> None:
    fields = {"title": "Morning", "shortDescription": "Wake up well.", "fullDescription": _description("sleep", 1, 60)}
    score = _score("play", fields, ["habit tracker"])

    assert _item(score, "titleKeyword").status == "fail"
    assert _item(score, "fullDescriptionDensity").points == 0
    priorities = [fix.priority for fix in score.fixes]
    assert priorities == sorted(priorities, key=["high", "medium", "low"].index)
    assert score.fixes[0].item == "titleKeyword"
    assert score.fixes[0].points_lost == 25
    assert score.total < 40


def test_without_targets_keyword_items_are_not_checked() -> None:
    score = _score("play", {"title": "Calm", "shortDescription": "Sleep better."}, [])

    not_checked = {item.id for item in score.items if item.status == "notChecked"}
    assert not_checked == {"titleKeyword", "shortDescriptionKeyword", "fullDescriptionDensity", "secondaryKeywords"}
    assert score.checked_max == 25  # stuffing 10 + character use 15
    assert score.primary_keyword is None
    assert any(fix.item == "titleKeyword" and fix.points_lost == 0 for fix in score.fixes)


def test_stuffing_loses_points() -> None:
    stuffed = " ".join(["meditation app for calm sleep"] * 12 + FILLER.split())
    score = _score("play", {"title": "Calm", "fullDescription": stuffed}, ["meditation"])

    assert _item(score, "noStuffing").points == 0
    assert _item(score, "fullDescriptionDensity").points == 0  # above 5 %


@pytest.mark.parametrize(
    ("count", "words", "expected"),
    [
        (0, 200, 0),
        (1, 0, 0),
        (1, 30, 10),  # too short to judge density: half points
        (1, 200, 10),  # 0.5 %
        (4, 200, 20),  # 2 %
        (6, 200, 20),  # 3 %, top of the range
        (8, 200, 15),  # 4 %: halfway down to the floor
        (10, 200, 10),  # 5 %
        (12, 200, 0),  # 6 %
    ],
)
def test_full_description_points(count: int, words: int, expected: float) -> None:
    assert full_description_points(count, words, 20) == pytest.approx(expected)


# --- App Store ---------------------------------------------------------------------------------------------


def test_app_store_keyword_field_not_checked_when_empty() -> None:
    score = _score("appStore", {"title": "Calm: Sleep & Meditation", "subtitle": "Relax, focus and sleep"}, ["sleep"])

    assert _item(score, "keywordFieldUse").status == "notChecked"
    assert _item(score, "screenshotKeywords").status == "notChecked"
    assert _item(score, "nameKeyword").status == "pass"
    assert _item(score, "subtitleKeyword").status == "pass"
    assert score.checked_max == 75


def test_app_store_full_listing() -> None:
    fields = {
        "title": "Calm: Sleep & Meditation App",
        "subtitle": "Relax, Focus and Breathe Daily",
        "keywordField": "anxiety,stress,insomnia,mindfulness,yoga,breathing,white noise,rain,nap,timer,mood,journal",
    }
    score = _score("appStore", fields, ["sleep", "relax"])

    assert _item(score, "keywordFieldUse").points == pytest.approx(15)
    assert _item(score, "noDuplicates").status == "pass"
    assert _item(score, "nameSubtitleUse").points == 10
    assert score.checked_max == 90
    assert score.total == 100


def test_app_store_duplicates_cost_points() -> None:
    fields = {
        "title": "Sleep Sounds",
        "subtitle": "Sleep better tonight",
        "keywordField": "sleep,sounds,rain,rain",
    }
    score = _score("appStore", fields, ["sleep"])
    item = _item(score, "noDuplicates")

    # subtitle "sleep" (name), keyword field "sleep" + "sounds" (name), "rain" twice: 4 duplicates
    assert item.points == 0
    assert item.status == "fail"
    assert "rain" in item.message


def test_secondary_keyword_in_subtitle_counts() -> None:
    score = _score("appStore", {"title": "Calm", "subtitle": "Meditation timer"}, ["sleep", "meditation"])

    assert _item(score, "nameKeyword").status == "fail"
    assert _item(score, "subtitleKeyword").status == "pass"


def test_paste_mode_has_no_score() -> None:
    result = analyze(mode="paste", language="en", text="Sleep well tonight.", target_keywords=["sleep"])

    assert result.score is None
    assert result.waste_check is None


# --- App Store screenshot item (score version 2, plan section 22.5) ------------------------------------------

SCREENSHOT_LISTING = {"title": "Calm: Sleep & Meditation", "subtitle": "Relax, focus and sleep"}


def _screenshot_item(captions: list[str], targets: list[str]) -> ScoreItem:
    result = analyze(
        mode="fields",
        language="en",
        store="appStore",
        fields=SCREENSHOT_LISTING,
        target_keywords=targets,
        screenshot_captions=captions,
    )
    assert result.score is not None
    return _item(result.score, "screenshotKeywords")


@pytest.mark.parametrize(
    ("captions", "points", "status"),
    [
        (["Fall asleep faster", "Better sleep tonight", "Daily calm"], 10, "pass"),  # main keyword in screenshot 2
        (["Fall asleep faster", "Daily calm", "Rain sounds", "Sleep stories"], 5, "partial"),  # main only in 4
        (["Relax in minutes", "Daily calm"], 5, "partial"),  # only the secondary keyword early
        (["Daily calm", "Rain sounds"], 0, "fail"),
        ([], 0, "fail"),  # captions sent but none found
        (["", "Better sleep"], 10, "pass"),  # empty captions keep their position
    ],
)
def test_screenshot_item_with_captions(captions: list[str], points: float, status: str) -> None:
    item = _screenshot_item(captions, ["sleep", "relax"])
    assert (item.points, item.status) == (points, status)


def test_screenshot_item_counts_toward_the_total_only_with_captions() -> None:
    without = analyze(
        mode="fields", language="en", store="appStore", fields=SCREENSHOT_LISTING, target_keywords=["sleep"]
    )
    with_captions = analyze(
        mode="fields",
        language="en",
        store="appStore",
        fields=SCREENSHOT_LISTING,
        target_keywords=["sleep"],
        screenshot_captions=["Sleep better"],
    )
    assert without.score is not None
    assert with_captions.score is not None
    assert with_captions.score.checked_max == without.score.checked_max + 10


def test_play_ignores_screenshot_captions() -> None:
    result = analyze(
        mode="fields",
        language="en",
        store="play",
        fields={"title": "Calm"},
        target_keywords=["sleep"],
        screenshot_captions=["Sleep better"],
    )
    assert result.score is not None
    assert all(item.id != "screenshotKeywords" for item in result.score.items)
