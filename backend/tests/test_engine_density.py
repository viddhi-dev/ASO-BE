"""Keyword engine analysis: n-grams, boundaries, density math, thresholds, targets, field limits, warnings."""

from collections.abc import Mapping, Sequence

import pytest

from app.engine import AnalysisResult, analyze
from app.engine.stores import Store, field_status
from app.engine.thresholds import MAX_PHRASES_PER_TABLE, density_level, target_status


def _paste(
    text: str,
    *,
    language: str = "en",
    store: Store | None = None,
    target_keywords: Sequence[str] = (),
    remove_stop_words: bool = True,
    min_count: int = 1,
) -> AnalysisResult:
    return analyze(
        mode="paste",
        language=language,
        store=store,
        text=text,
        target_keywords=target_keywords,
        remove_stop_words=remove_stop_words,
        min_count=min_count,
    )


def _fields(
    store: Store,
    fields: Mapping[str, str],
    *,
    target_keywords: Sequence[str] = (),
    remove_stop_words: bool = True,
    language: str = "en",
) -> AnalysisResult:
    return analyze(
        mode="fields",
        language=language,
        store=store,
        fields=fields,
        target_keywords=target_keywords,
        remove_stop_words=remove_stop_words,
    )


def _counts(result: AnalysisResult, n: int) -> dict[str, int]:
    table = {1: result.keywords.one, 2: result.keywords.two, 3: result.keywords.three}[n]
    return {row.phrase: row.count for row in table}


def _filler(count: int, prefix: str = "word") -> str:
    """Distinct non-stop words (letters + digits are never lemmatized)."""
    return " ".join(f"{prefix}{i:03d}" for i in range(count))


def _codes(result: AnalysisResult) -> list[tuple[str, str | None]]:
    return [(warning.code, warning.keyword or warning.field) for warning in result.warnings]


# --- counting --------------------------------------------------------------------------------------------


def test_total_words_include_stop_words_and_tables_drop_them() -> None:
    result = _paste("The sleep app and the sleep tracker")

    assert result.stats.total_words == 7
    assert result.stats.unique_words == 5  # the, sleep, app, and, tracker
    assert result.stats.stop_words_removed == 3
    assert _counts(result, 1) == {"sleep": 2, "app": 1, "tracker": 1}


def test_stop_words_kept_when_option_is_off() -> None:
    result = _paste("The sleep app and the sleep tracker", remove_stop_words=False)

    assert result.stats.stop_words_removed == 0
    assert _counts(result, 1) == {"sleep": 2, "the": 2, "and": 1, "app": 1, "tracker": 1}
    assert "and the" in _counts(result, 2)


def test_ngrams_may_hold_stop_words_inside_but_not_at_the_edges() -> None:
    result = _paste("Sleep track of time")

    assert _counts(result, 2) == {"sleep track": 1}  # "track of" and "of time" dropped
    assert _counts(result, 3) == {"track of time": 1}  # "sleep track of" ends with a stop word


def test_lemmas_merge_and_show_the_most_frequent_surface_form() -> None:
    result = _paste("Sleep trackers. Sleep tracker. Best sleep tracker")

    assert _counts(result, 1) == {"sleep": 3, "tracker": 3, "best": 1}
    assert _counts(result, 2) == {"sleep tracker": 3, "best sleep": 1}


def test_surface_tie_goes_to_alphabetical_first_and_majority_wins() -> None:
    assert _counts(_paste("trackers. tracker"), 1) == {"tracker": 2}
    assert _counts(_paste("trackers. trackers. tracker"), 1) == {"trackers": 3}


@pytest.mark.parametrize("separator", [". ", "! ", "? ", "\n", "। "])
def test_phrases_do_not_cross_sentence_boundaries(separator: str) -> None:
    result = _paste(f"calm sleep{separator}tracker app")

    assert "sleep tracker" not in _counts(result, 2)
    assert _counts(result, 2) == {"calm sleep": 1, "tracker app": 1}


def test_decimal_point_is_not_a_boundary() -> None:
    assert _counts(_paste("Rated 4.8 stars"), 2) == {"rated 4.8": 1, "4.8 stars": 1}


def test_phrases_do_not_cross_fields_and_count_per_field() -> None:
    result = _fields("play", {"title": "Calm sleep", "shortDescription": "Tracker app for sleep"})

    two = {row.phrase: row.fields for row in result.keywords.two}
    assert "sleep tracker" not in two
    assert two == {"calm sleep": {"title": 1}, "tracker app": {"shortDescription": 1}}
    one = {row.phrase: row.fields for row in result.keywords.one}
    assert one["sleep"] == {"title": 1, "shortDescription": 1}


def test_keyword_field_commas_end_phrases() -> None:
    result = _fields("appStore", {"keywordField": "sleep,tracker,white noise, rain sounds"})

    assert _counts(result, 2) == {"white noise": 1, "rain sounds": 1}
    assert result.stats.sentences == 1  # commas end phrases, not sentences
    assert result.keywords.two[0].fields == {"keywordField": 1}


def test_commas_end_phrases_in_every_field_but_not_sentences() -> None:
    result = _fields("appStore", {"subtitle": "Sleep, tracker"})

    assert "sleep tracker" not in _counts(result, 2)
    assert result.stats.sentences == 1


def test_title_separators_end_phrases() -> None:
    result = _fields("appStore", {"title": "Habit Tracker: Daily Routine Planner"})

    assert _counts(result, 2) == {"habit tracker": 1, "daily routine": 1, "routine planner": 1}  # no "tracker daily"
    assert _counts(_fields("play", {"title": "Habit Tracker \N{EN DASH} Routine"}), 2) == {"habit tracker": 1}


def test_description_separators_and_missing_space_after_a_period() -> None:
    result = _paste("Track habits.Build routines. Log your morning, friends, export offline; syncs")

    two = _counts(result, 2)
    assert {"track habits", "build routines"} <= set(two)
    assert two.keys().isdisjoint({"habits build", "morning friends", "friends export", "offline syncs"})
    assert result.stats.sentences == 3


def test_density_is_count_over_all_words_for_every_n() -> None:
    result = _paste("The sleep app and the sleep tracker")  # 7 words

    assert result.keywords.one[0].phrase == "sleep"
    assert result.keywords.one[0].density == 28.57  # 2 / 7
    assert result.keywords.two[0].density == 14.29  # 1 / 7, same denominator


def test_sorted_by_count_then_phrase_and_min_count_filters() -> None:
    result = _paste("zeta alpha. zeta beta. alpha zeta")

    assert [row.phrase for row in result.keywords.one] == ["zeta", "alpha", "beta"]
    assert _counts(_paste("zeta alpha. zeta beta. alpha zeta", min_count=2), 1) == {"zeta": 3, "alpha": 2}


def test_tables_are_capped() -> None:
    result = _paste(_filler(MAX_PHRASES_PER_TABLE + 50))

    assert len(result.keywords.one) == MAX_PHRASES_PER_TABLE
    assert len(result.keywords.two) == MAX_PHRASES_PER_TABLE


def test_paste_mode_has_no_fields_and_echoes_store() -> None:
    result = _paste("sleep app", store="appStore")

    assert result.mode == "paste"
    assert result.store == "appStore"
    assert result.fields == []
    assert result.keywords.one[0].fields == {}
    assert _paste("sleep app").store is None


def test_stats_characters_and_sentences() -> None:
    result = _paste("Calm 🌙 app.\nSleep better!")

    assert result.stats.characters == 25
    assert result.stats.characters_no_spaces == 21
    assert result.stats.sentences == 2


def test_hindi_text() -> None:
    result = _paste("यह ऐप नींद के लिए सबसे अच्छा ऐप है। नींद ट्रैकर", language="hi")

    assert result.stats.total_words == 11
    assert _counts(result, 1) == {"ऐप": 2, "नींद": 2, "अच्छा": 1, "ट्रैकर": 1}
    assert _counts(result, 2) == {"ऐप नींद": 1, "अच्छा ऐप": 1, "नींद ट्रैकर": 1}  # "यह ऐप", "ऐप है": stop edges


def test_aso_keywords_that_stopwords_iso_lists_are_counted() -> None:
    result = _paste(
        "TV remote for every TV. TV remote control app. Smart TV remote. Use your phone as a TV remote. "
        "Web browser and call recorder."
    )

    assert _counts(result, 1)["tv"] == 5
    assert result.keywords.one[0].density == 20.83  # 5 of 24 words
    assert {"tv remote": 4, "web browser": 1, "call recorder": 1}.items() <= _counts(result, 2).items()


def test_stuffed_aso_keyword_from_the_stop_list_is_flagged() -> None:
    text = ". ".join(f"tv {_filler(14, f'w{i}x')}" for i in range(4))  # 60 words, "tv" 6.67%

    assert ("KEYWORD_STUFFING", "tv") in _codes(_paste(text))


def test_russian_keyword_from_the_stop_list_is_flagged() -> None:
    text = ". ".join(f"деньги {_filler(8, f'w{i}x')}" for i in range(6))  # 54 words, "деньги" 11.11%

    assert ("KEYWORD_STUFFING", "деньги") in _codes(_paste(text, language="ru"))


def test_every_form_of_a_lemma_counts_together() -> None:
    assert _counts(_paste("Word games for kids. Find words in word games."), 1)["word"] == 3

    names = _paste("Baby name generator: thousands of baby names. Baby name ideas.")
    assert _counts(names, 1)["name"] == 3
    assert _counts(names, 2)["baby name"] == 3


def test_agent_nouns_and_gerunds_stay_separate_keywords() -> None:
    result = _paste(
        "Dating app for singles. Date night ideas. Gamer tag. Game night. Meeting notes. Meetings and meeting minutes."
    )

    one = _counts(result, 1)
    assert (one["game"], one["gamer"], one["meeting"], one["dating"], one["date"]) == (1, 1, 3, 1, 1)


def test_trademark_signs_do_not_break_keywords() -> None:
    result = _fields("play", {"title": "Habit Tracker\N{TRADE MARK SIGN} \N{EN DASH} Routine"})

    assert _counts(result, 1) == {"habit": 1, "tracker": 1, "routine": 1}
    assert _counts(result, 2) == {"habit tracker": 1}


def test_turkish_capital_i_forms_count_together() -> None:
    dotted, dotless = "\N{LATIN CAPITAL LETTER I WITH DOT ABOVE}", "\N{LATIN SMALL LETTER DOTLESS I}"
    text = (
        f"{dotted}ngilizce \u00f6\u011fren. ingilizce kelime {dotted}NG{dotted}L{dotted}ZCE "
        f"I\u015eIK {dotless}\u015f{dotless}k"
    )

    result = _paste(text, language="tr", target_keywords=["ingilizce"])

    one = _counts(result, 1)
    assert one["ingilizce"] == 3
    assert one[f"{dotless}\u015f{dotless}k"] == 2
    assert result.stats.unique_words == 4
    assert result.targets[0].count == 3


def test_arabic_tatweel_and_harakat_do_not_split_keywords() -> None:
    assert (
        _counts(
            _paste(
                "\u062a\u0637\u0628\u064a\u0642 \u062a\u0640\u062a\u0640\u0628\u0639 \u062a\u062a\u0628\u0639",
                language="ar",
            ),
            1,
        )["\u062a\u062a\u0628\u0639"]
        == 2
    )
    harakat = _paste("\u0643\u0650\u062a\u0627\u0628 \u0643\u062a\u0627\u0628 \u0643\u062a\u0627\u0628", language="ar")
    assert [(row.phrase, row.count) for row in harakat.keywords.one] == [("\u0643\u062a\u0627\u0628", 3)]


def test_german_sharp_s_forms_count_together() -> None:
    assert _counts(_paste("Fu\u00df und F\u00fc\u00dfe", language="de"), 1) == {"fu\u00df": 2}


def test_arabic_and_russian_text() -> None:
    assert _counts(_paste("تطبيق رائع في النوم. تطبيق النوم", language="ar"), 1) == {
        "تطبيق": 2,
        "النوم": 2,
        "رائع": 1,
    }
    russian = _paste("Лучшее приложение для сна. Приложения для сна", language="ru")
    assert _counts(russian, 1) == {"сна": 2, "приложение": 2, "лучшее": 1}  # "приложения" merged
    assert _counts(russian, 3) == {"приложение для сна": 2}


# --- thresholds ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("density", "count", "total", "expected"),
    [
        (5.01, 3, 50, "stuffing"),
        (5.0, 3, 50, "high"),
        (3.01, 3, 50, "high"),
        (3.0, 3, 50, None),
        (10.0, 2, 50, None),  # needs at least 3 occurrences
        (10.0, 3, 49, None),  # short text is not judged
    ],
)
def test_density_level(density: float, count: int, total: int, expected: str | None) -> None:
    assert density_level(density, count, total) == expected


@pytest.mark.parametrize(
    ("density", "count", "total", "expected"),
    [
        (0.0, 0, 200, "missing"),
        (0.0, 0, 10, "missing"),
        (40.0, 4, 10, "ok"),  # short text: present is enough
        (0.5, 1, 200, "low"),
        (1.0, 2, 200, "ok"),
        (3.0, 6, 200, "ok"),
        (3.5, 7, 200, "high"),
        (5.0, 10, 200, "high"),
        (5.5, 11, 200, "stuffing"),
        (4.0, 2, 50, "ok"),  # two mentions are not over-use: same minimum count as the warnings
        (10.0, 2, 50, "ok"),
    ],
)
def test_target_status(density: float, count: int, total: int, expected: str) -> None:
    assert target_status(density, count, total) == expected


@pytest.mark.parametrize(
    ("length", "expected"), [(0, "empty"), (1, "ok"), (26, "ok"), (27, "near"), (30, "near"), (31, "over")]
)
def test_field_status(length: int, expected: str) -> None:
    assert field_status(length, 30) == expected


# --- targets ---------------------------------------------------------------------------------------------


def test_target_statuses_in_long_text() -> None:
    # 200 words; "sleep tracker" 4 times = 2% (ok), "white noise" once = 0.5% (low).
    text = ". ".join(
        [
            *(f"sleep tracker {_filler(38, f'a{i}x')}" for i in range(4)),
            f"white noise {_filler(38, 'b')}",
        ]
    )
    result = _paste(text, target_keywords=["Sleep Trackers", "white noise", "yoga"])

    assert result.stats.total_words == 200
    assert [(t.keyword, t.count, t.density, t.status) for t in result.targets] == [
        ("Sleep Trackers", 4, 2.0, "ok"),  # matched through lemmas and case folding
        ("white noise", 1, 0.5, "low"),
        ("yoga", 0, 0.0, "missing"),
    ]
    assert ("TARGET_UNDERUSED", "white noise") in _codes(result)
    assert ("TARGET_MISSING", "yoga") in _codes(result)


def test_target_counts_per_field_and_ignores_stop_word_option() -> None:
    fields = {"title": "Track of time", "fullDescription": "Keep track of time. Track of time daily."}
    result = _fields("play", fields, target_keywords=["track of time", "of"], remove_stop_words=True)

    assert result.targets[0].count == 3
    assert result.targets[0].fields == {"title": 1, "fullDescription": 2}
    assert result.targets[1].count == 3  # a stop word target is still counted


def test_target_status_matches_the_warnings_below_the_minimum_count() -> None:
    result = _paste(f"habit habit {_filler(48)}", target_keywords=["habit"])  # 50 words, 4%

    assert result.targets[0].status == "ok"
    assert result.warnings == []


# --- App Store targets: indexed fields decide, not density ------------------------------------------------


def test_app_store_target_in_an_indexed_field_is_ok_whatever_its_density() -> None:
    result = _fields(
        "appStore", {"title": "Habit Tracker", "fullDescription": _filler(141)}, target_keywords=["habit tracker"]
    )

    assert [(t.status, t.density) for t in result.targets] == [("ok", 0.7)]
    assert [w for w in result.warnings if w.keyword] == []


def test_app_store_target_only_in_unindexed_fields_is_underused() -> None:
    description = f"habit tracker. habit tracker. habit tracker. {_filler(135)}"
    result = _fields("appStore", {"title": "Calm", "fullDescription": description}, target_keywords=["habit tracker"])

    assert result.targets[0].status == "low"
    assert result.targets[0].density == 2.11  # healthy on Google Play, but Apple does not index it
    warning = next(w for w in result.warnings if w.keyword == "habit tracker")
    assert (warning.code, warning.severity) == ("TARGET_UNDERUSED", "medium")
    assert warning.message == (
        'Target keyword "habit tracker" appears only in the description, which Apple does not index for search. '
        "Add it to the app name, subtitle or keyword field."
    )


def test_app_store_target_words_spread_over_indexed_fields_are_combined() -> None:
    fields = {"subtitle": "Daily routine planner", "keywordField": "goals,streak,habit"}
    result = _fields("appStore", fields, target_keywords=["goal planner", "yoga"])

    assert [(t.keyword, t.status) for t in result.targets] == [("goal planner", "low"), ("yoga", "missing")]
    warning = next(w for w in result.warnings if w.keyword == "goal planner")
    assert (warning.code, warning.severity) == ("TARGET_UNDERUSED", "low")
    assert "its words are in the Subtitle and Keyword field" in warning.message
    assert ("TARGET_MISSING", "yoga") in _codes(result)


def test_play_store_targets_still_use_density() -> None:
    result = _fields(
        "play", {"title": "Habit Tracker", "fullDescription": _filler(141)}, target_keywords=["habit tracker"]
    )

    assert result.targets[0].status == "low"
    assert ("TARGET_UNDERUSED", "habit tracker") in _codes(result)


def test_short_text_target_present_is_ok() -> None:
    result = _paste("sleep sleep sleep app", target_keywords=["sleep"])

    assert result.targets[0].status == "ok"
    assert result.warnings == []  # under 50 words: no density warnings either


# --- warnings --------------------------------------------------------------------------------------------


def test_keyword_stuffing_warning() -> None:
    text = ". ".join(f"sleep {_filler(14, f'w{i}x')}" for i in range(4))  # 60 words, "sleep" 6.67%

    result = _paste(text)

    assert _codes(result) == [("KEYWORD_STUFFING", "sleep")]
    warning = result.warnings[0]
    assert warning.severity == "high"
    assert warning.message.startswith('"sleep" is 6.67% of all words (4 times).')


def test_high_density_warning() -> None:
    text = ". ".join(f"sleep {_filler(25, f'w{i}x')}" for i in range(3))  # 78 words, "sleep" 3.85%

    result = _paste(text)

    assert _codes(result) == [("HIGH_DENSITY", "sleep")]
    assert result.warnings[0].severity == "medium"


def test_stop_words_are_never_flagged_as_stuffing() -> None:
    text = ". ".join(f"the {_filler(14, f'w{i}x')}" for i in range(4))

    assert _paste(text, remove_stop_words=False).warnings == []


def test_long_target_gets_a_density_warning_too() -> None:
    text = ". ".join(f"deep sleep sound machine {_filler(11, f'w{i}x')}" for i in range(4))  # 60 words

    result = _paste(text, target_keywords=["deep sleep sound machine"])

    assert result.targets[0].status == "stuffing"
    assert ("KEYWORD_STUFFING", "deep sleep sound machine") in _codes(result)
    assert ("KEYWORD_STUFFING", "deep sleep sound") in _codes(result)


def test_field_warnings_play() -> None:
    result = _fields("play", {"title": "Sleep Tracker: Calm Night Sounds App"})  # 36 characters

    assert _codes(result) == [
        ("FIELD_OVER_LIMIT", "title"),
        ("FIELD_EMPTY", "shortDescription"),
        ("FIELD_EMPTY", "fullDescription"),
    ]
    assert result.warnings[0].message == "Title is 36 characters; the Google Play limit is 30."
    assert [warning.severity for warning in result.warnings] == ["high", "low", "low"]


def test_field_warnings_app_store_not_indexed() -> None:
    fields = {"title": "Calm", "subtitle": "Sleep", "keywordField": "rain", "promotionalText": "New stories"}
    result = _fields("appStore", fields)

    assert _codes(result) == [("FIELD_NOT_INDEXED", "promotionalText")]  # empty description: not indexed, no warning
    assert "Apple does not index the promotional text" in result.warnings[0].message


def test_warnings_sorted_by_severity() -> None:
    result = _fields("appStore", {"title": "Calm", "promotionalText": "x" * 171}, target_keywords=["calm", "yoga"])

    assert [warning.severity for warning in result.warnings] == ["high", "high", "low", "low", "low"]
    assert _codes(result) == [
        ("FIELD_OVER_LIMIT", "promotionalText"),
        ("TARGET_MISSING", "yoga"),
        ("FIELD_EMPTY", "subtitle"),
        ("FIELD_EMPTY", "keywordField"),
        ("FIELD_NOT_INDEXED", "promotionalText"),
    ]


def test_blank_field_counts_as_empty_and_spaces_are_not_counted() -> None:
    result = _fields("appStore", {"title": "  Calm  ", "subtitle": "   "})

    assert [(f.field, f.length, f.status) for f in result.fields[:2]] == [("title", 4, "ok"), ("subtitle", 0, "empty")]
    assert ("FIELD_EMPTY", "subtitle") in _codes(result)


def test_field_stats_follow_store_order_with_nfc_length_and_words() -> None:
    result = _fields("play", {"fullDescription": "Great app", "title": "Cafe\N{COMBINING ACUTE ACCENT} sleep"})

    assert [(f.field, f.label, f.length, f.limit, f.status, f.indexed, f.words) for f in result.fields] == [
        ("title", "Title", 10, 30, "ok", True, 2),
        ("shortDescription", "Short description", 0, 80, "empty", True, 0),
        ("fullDescription", "Full description", 9, 4000, "ok", True, 2),
    ]


# --- invalid input ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "paste", "language": "ja", "text": "x"},
        {"mode": "fields", "language": "en", "fields": {"title": "x"}},
        {"mode": "fields", "language": "en", "store": "play", "fields": {"subtitle": "x"}},
        {"mode": "paste", "language": "en"},
    ],
)
def test_impossible_input_raises(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"."):
        analyze(**kwargs)  # type: ignore[arg-type]  # deliberately invalid combinations
