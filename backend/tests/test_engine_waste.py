"""App Store waste check (app/engine/waste.py) through analyze()."""

from app.engine import analyze
from app.engine.results import WasteCheck
from app.engine.waste import comma_space_chars


def _waste(fields: dict[str, str], language: str = "en") -> WasteCheck:
    result = analyze(mode="fields", language=language, store="appStore", fields=fields)
    assert result.waste_check is not None
    return result.waste_check


def _codes(check: WasteCheck) -> list[tuple[str, str | None]]:
    return [(issue.code, issue.word) for issue in check.issues]


def test_clean_listing_has_no_waste() -> None:
    check = _waste({"title": "Calm", "subtitle": "Sleep and relax", "keywordField": "meditation,anxiety,yoga"})

    assert check.issues == []
    assert check.wasted_chars == 0
    assert check.keyword_field_chars == len("meditation,anxiety,yoga")


def test_word_already_in_name_or_subtitle() -> None:
    check = _waste({"title": "Calm Sleep", "subtitle": "Relax tonight", "keywordField": "sleep,relax,yoga"})

    assert ("KEYWORD_IN_NAME", "sleep") in _codes(check)
    assert ("KEYWORD_IN_NAME", "relax") in _codes(check)
    sleep = next(issue for issue in check.issues if issue.word == "sleep")
    assert sleep.wasted_chars == len("sleep") + 1
    assert "app name" in sleep.message


def test_repeat_and_plural_in_keyword_field() -> None:
    check = _waste({"title": "Calm", "keywordField": "habit,habits,timer,timer"})

    assert ("PLURAL_REPEATED", "habits") in _codes(check)
    assert ("KEYWORD_REPEATED", "timer") in _codes(check)


def test_each_word_is_reported_once_per_code() -> None:
    check = _waste({"title": "Calm", "keywordField": "timer,timer,timer"})

    assert _codes(check) == [("KEYWORD_REPEATED", "timer")]


def test_spaces_around_commas() -> None:
    check = _waste({"title": "Calm", "keywordField": " yoga, focus ,nap "})

    issue = next(issue for issue in check.issues if issue.code == "SPACE_AFTER_COMMA")
    assert issue.wasted_chars == 4
    assert comma_space_chars("yoga,focus") == 0
    assert comma_space_chars("white noise,rain") == 0  # a space inside a phrase is not around a comma


def test_stop_word_in_keyword_field() -> None:
    check = _waste({"title": "Calm", "keywordField": "the,yoga,and"})

    assert ("STOP_WORD_IN_KEYWORDS", "the") in _codes(check)
    assert ("STOP_WORD_IN_KEYWORDS", "and") in _codes(check)


def test_name_and_subtitle_duplicate() -> None:
    check = _waste({"title": "Sleep Sounds", "subtitle": "Sleep better"})

    assert _codes(check) == [("NAME_SUBTITLE_DUPLICATE", "sleep")]
    assert check.wasted_chars == len("sleep") + 1


def test_stop_words_do_not_count_as_duplicates() -> None:
    check = _waste({"title": "Sleep and Relax", "subtitle": "Rest and recharge"})

    assert check.issues == []


def test_play_has_no_waste_check() -> None:
    result = analyze(mode="fields", language="en", store="play", fields={"title": "Calm", "shortDescription": "Calm"})

    assert result.waste_check is None
    assert result.score is not None
