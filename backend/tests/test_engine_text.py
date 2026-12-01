"""Keyword engine text layer: normalization, tokenization, segmentation, stop words and lemmas."""

import pytest

from app.engine.lemmatize import MAX_LEMMA_TOKEN_CHARS, clear_lemma_cache, lemma, lemma_cache_size
from app.engine.ngrams import token_for
from app.engine.normalize import fold, lower_text, nfc_length, non_space_length, normalize_text, prepare_text
from app.engine.stopwords import ASO_KEYWORDS_KEPT, stop_words
from app.engine.tokenize import split_segments, split_sentences, tokenize


def _words(text: str) -> list[str]:
    return tokenize(normalize_text(text))


def _fullwidth(text: str) -> str:
    """ASCII letters as their full-width forms (U+FF01 to U+FF5E), as typed with some CJK keyboards."""
    return "".join(chr(ord(char) + 0xFEE0) if "!" <= char <= "~" else char for char in text)


# --- normalize -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (_fullwidth("SLEEP Tracker"), "sleep tracker"),  # NFKC: full-width letters
        ("ﬁtness", "fitness"),  # NFKC: ligature
        ("Don\N{RIGHT SINGLE QUOTATION MARK}t", "don't"),  # typographic apostrophe
        ("to\N{NON-BREAKING HYPHEN}do", "to-do"),  # non-breaking hyphen
        ("Straße", "straße"),  # lower(), not casefold(): the phrase must still match the user's text
        ("Calm ❤\N{VARIATION SELECTOR-16}", "calm ❤"),  # variation selector removed
        ("a\N{ZERO WIDTH SPACE}b", "a b"),  # zero width space separates words
        ("Tracker\N{TRADE MARK SIGN} app", "tracker  app"),  # NFKC would spell it "trackertm"
        ("Calm\N{SERVICE MARK}\N{REGISTERED SIGN}\N{COPYRIGHT SIGN}", "calm   "),
        ("\N{LATIN CAPITAL LETTER I WITH DOT ABOVE}stanbul", "istanbul"),  # no stray U+0307 outside Turkish
        ("\u062a\u0640\u0640\u062a\u0628\u0639", "\u062a\u062a\u0628\u0639"),  # Arabic tatweel removed
    ],
)
def test_normalize_text(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


def test_trademark_signs_do_not_stick_to_words() -> None:
    assert _words("Habit Tracker\N{TRADE MARK SIGN} \N{EN DASH} Routine") == ["habit", "tracker", "routine"]
    assert _words("Calm\N{TRADE MARK SIGN}: Sleep") == ["calm", "sleep"]


_DOTTED_I = "\N{LATIN CAPITAL LETTER I WITH DOT ABOVE}"
_DOTLESS_I = "\N{LATIN SMALL LETTER DOTLESS I}"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (f"{_DOTTED_I}ngilizce", "ingilizce"),
        (f"{_DOTTED_I}NG{_DOTTED_I}L{_DOTTED_I}ZCE", "ingilizce"),
        (
            "I\N{LATIN CAPITAL LETTER S WITH CEDILLA}IK",
            f"{_DOTLESS_I}\N{LATIN SMALL LETTER S WITH CEDILLA}{_DOTLESS_I}k",
        ),
        ("I\N{COMBINING DOT ABOVE}stanbul", "istanbul"),  # decomposed capital I with dot, composed by NFKC
    ],
)
def test_turkish_case_rules(raw: str, expected: str) -> None:
    assert normalize_text(raw, "tr") == expected


def test_dotless_capital_i_rule_is_only_for_turkish() -> None:
    assert lower_text("ISIK", "en") == "isik"
    assert lower_text("ISIK", "tr") == f"{_DOTLESS_I}s{_DOTLESS_I}k"


def test_prepare_text_keeps_case() -> None:
    assert prepare_text("Habit Tracker\N{TRADE MARK SIGN}") == "Habit Tracker "


def test_fold_is_case_insensitive_key() -> None:
    assert fold("straße") == "strasse"
    assert fold("ÄPP") == "äpp"


def test_fold_ignores_arabic_harakat() -> None:
    assert fold("\u0643\u0650\u062a\u0627\u0628") == "\u0643\u062a\u0627\u0628"  # kasra dropped
    assert fold("\u062a\u064e\u0637\u0652\u0628\u0650\u064a\u0642\u064c") == "\u062a\u0637\u0628\u064a\u0642"


def test_nfc_length_counts_code_points_after_nfc() -> None:
    assert nfc_length("Cafe\N{COMBINING ACUTE ACCENT}") == 4  # e + combining acute -> é
    assert nfc_length("café") == 4
    assert nfc_length("Calm 🌙") == 6  # one emoji = one code point
    assert nfc_length("") == 0


def test_non_space_length() -> None:
    assert non_space_length("Sleep app\n\tnow ") == 11


# --- tokenize --------------------------------------------------------------------------------------------


def test_tokenize_strips_punctuation_keeps_hyphens_apostrophes_and_numbers() -> None:
    text = "Hello, world! It's a to-do app (v2.0) rated 4.8 by 1,000 users in 2024."
    assert _words(text) == [
        "hello", "world", "it's", "a", "to-do", "app", "v2.0", "rated", "4.8", "by", "1,000", "users", "in", "2024",
    ]  # fmt: skip


def test_tokenize_drops_edge_hyphens_and_quotes() -> None:
    assert _words("'quoted' -dash- end- --") == ["quoted", "dash", "end"]


def test_tokenize_strips_emoji() -> None:
    vs16, zwj, keycap = "\N{VARIATION SELECTOR-16}", "\N{ZERO WIDTH JOINER}", "\N{COMBINING ENCLOSING KEYCAP}"
    heart = f"❤{vs16}"
    family = f"👨{zwj}👩{zwj}👧"
    keycaps = f"1{vs16}{keycap} #{vs16}{keycap}"

    assert _words(f"{heart} Love {family} it {keycaps} 🌙✨") == ["love", "it"]


def test_tokenize_hindi_keeps_combining_marks() -> None:
    assert _words("हिन्दी ऐप डाउनलोड करें।") == ["हिन्दी", "ऐप", "डाउनलोड", "करें"]


def test_tokenize_arabic_keeps_harakat() -> None:
    assert _words("تَطْبِيقٌ رائع، للنوم!") == ["تَطْبِيقٌ", "رائع", "للنوم"]


def test_tokenize_russian() -> None:
    assert _words("Лучшее приложение для сна.") == ["лучшее", "приложение", "для", "сна"]


def test_tokenize_non_latin_digits() -> None:
    assert _words("٣ تطبيقات") == ["٣", "تطبيقات"]


# --- segments --------------------------------------------------------------------------------------------


def _segment_words(text: str, *, keyword_field: bool = False) -> list[list[str]]:
    segments = split_segments(prepare_text(text), keyword_field=keyword_field)
    return [words for segment in segments if (words := tokenize(lower_text(segment)))]


def test_sentence_boundaries() -> None:
    text = "One two. Three! Four? Five\nSix\r\nSeven"
    assert _segment_words(text) == [["one", "two"], ["three"], ["four"], ["five"], ["six"], ["seven"]]


def test_dot_inside_numbers_and_domains_is_not_a_boundary() -> None:
    assert _segment_words("Rated 4.8 stars. Visit example.com now") == [
        ["rated", "4.8", "stars"],
        ["visit", "example", "com", "now"],
    ]


def test_hindi_danda_and_arabic_question_mark_end_sentences() -> None:
    assert _segment_words("नींद ऐप। ध्यान") == [["नींद", "ऐप"], ["ध्यान"]]
    assert _segment_words("تطبيق؟ النوم") == [["تطبيق"], ["النوم"]]


def test_commas_end_phrases_but_not_numbers() -> None:
    assert _segment_words("sleep,relax , white noise") == [["sleep"], ["relax"], ["white", "noise"]]
    assert _segment_words("Rated by 1,000 users, daily") == [["rated", "by", "1,000", "users"], ["daily"]]
    assert _segment_words("نوم،استرخاء") == [["نوم"], ["استرخاء"]]


def test_keyword_field_splits_every_comma() -> None:
    assert _segment_words("sleep,relax , white noise", keyword_field=True) == [["sleep"], ["relax"], ["white", "noise"]]
    assert _segment_words("1,000,app", keyword_field=True) == [["1"], ["000"], ["app"]]


@pytest.mark.parametrize(
    "separator",
    [
        ": ",
        "; ",
        " | ",
        " \N{BULLET} ",
        " \N{MIDDLE DOT} ",
        " - ",
        " \N{EN DASH} ",
        " \N{EM DASH} ",
        "\N{EM DASH}",
        "\uff1a",
    ],
)
def test_title_separators_end_phrases(separator: str) -> None:
    assert _segment_words(f"Habit Tracker{separator}Daily Planner") == [["habit", "tracker"], ["daily", "planner"]]


def test_intra_word_hyphen_and_unspaced_hyphen_do_not_end_phrases() -> None:
    assert _segment_words("to-do list") == [["to-do", "list"]]
    assert _segment_words("habit -tracker") == [["habit", "tracker"]]


def test_period_before_a_capital_letter_ends_a_sentence() -> None:
    assert _segment_words("Track habits.Build routines") == [["track", "habits"], ["build", "routines"]]
    assert _segment_words("visit example.com now") == [["visit", "example", "com", "now"]]


def test_split_sentences_ignores_phrase_separators() -> None:
    assert len(split_sentences("a, b; c: d | e - f")) == 1


# --- stop words ------------------------------------------------------------------------------------------


def test_english_stop_words() -> None:
    words = stop_words("en")
    assert {"the", "of", "and", "for", "with", "you"} <= words
    assert {"sleep", "tracker", "app", "time"}.isdisjoint(words)


def test_aso_keywords_and_numbers_are_not_stop_words() -> None:
    words = stop_words("en")
    assert {"free", "new", "best", "find", "home", "world"}.isdisjoint(words)  # listed by stopwords-iso
    assert "10" not in words  # "10" is in the stopwords-iso list too


@pytest.mark.parametrize(
    ("language", "stop", "keyword"),
    [("hi", "के", "नींद"), ("ar", "في", "تطبيق"), ("ru", "для", "приложение"), ("de", "und", "schlaf")],
)
def test_stop_words_per_language(language: str, stop: str, keyword: str) -> None:
    assert stop in stop_words(language)
    assert keyword not in stop_words(language)


# stopwords-iso lists these real store search terms; they must stay keywords (all are in the raw lists).
_KEPT_KEYWORDS: dict[str, list[str]] = {
    "en": [
        *("tv", "web", "site", "run", "call", "face", "group", "number", "order", "orders", "name", "date"),
        *("today", "room", "words", "page", "system", "information", "side", "big", "small", "old", "works"),
    ],
    "es": ["mejor", "nuevo", "nueva", "tiempo", "trabajo", "día"],
    "pt": ["novo", "nova", "tempo", "trabalho", "dia"],
    "fr": ["nouveau", "nouveaux"],
    "de": ["neue", "zeit", "tag", "gut"],
    "it": ["nuovo", "tempo", "giorno", "mondo", "vita"],
    "ru": ["новый", "время", "день", "деньги", "дом", "жизнь", "работа", "мир"],
    "tr": ["en", "iyi", "iş"],
    "id": ["baru", "hari", "waktu"],
    "hi": ["घर"],
    "ar": ["يوم"],
}


@pytest.mark.parametrize(("language", "words"), _KEPT_KEYWORDS.items())
def test_aso_keywords_survive_stop_word_removal(language: str, words: list[str]) -> None:
    assert set(words).isdisjoint(stop_words(language))


def test_every_kept_keyword_is_written_normalized() -> None:
    for language, words in ASO_KEYWORDS_KEPT.items():
        assert all(word == normalize_text(word, language) for word in words), language


def test_stop_words_unknown_language_is_empty_and_sets_are_cached() -> None:
    assert stop_words("xx") == frozenset()
    assert stop_words("en") is stop_words("en")


# --- lemmas ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("token", "language", "expected"),
    [
        ("trackers", "en", "tracker"),
        ("tracker", "en", "tracker"),
        ("stories", "en", "story"),
        ("häuser", "de", "haus"),  # umlaut plural: compared without the accent
        ("aplicaciones", "es", "aplicación"),
        ("приложения", "ru", "приложение"),
        ("uygulamalar", "tr", "uygulama"),
        ("children", "en", "child"),
        ("better", "en", "better"),  # simplemma says "good": a different search keyword
        ("best", "en", "best"),  # simplemma says "good"
        ("mice", "en", "mice"),  # simplemma says "mouse"
        ("تطبيقات", "ar", "تطبيقات"),  # no Arabic dictionary: identity
        ("2024", "en", "2024"),  # numbers are never lemmatized
        ("gamer", "en", "gamer"),  # simplemma says "game": a different keyword
        ("gamers", "en", "gamer"),
        ("dating", "en", "dating"),  # simplemma says "date"
        ("meeting", "en", "meeting"),  # simplemma says "meet"
        ("meetings", "en", "meeting"),
        ("players", "en", "player"),
        ("straße", "de", "strasse"),  # looked up as written, not as the folded "strasse"
        ("straßen", "de", "strasse"),
        ("tage", "de", "tag"),  # capitalized lookup: the noun "Tag", not the verb "tagen"
    ],
)
def test_lemma(token: str, language: str, expected: str) -> None:
    assert lemma(token, language) == expected


def test_german_sharp_s_forms_share_one_key() -> None:
    assert lemma("fuß", "de") == lemma("füße", "de") == "fuss"


def test_long_tokens_are_not_lemmatized_or_cached() -> None:
    clear_lemma_cache()
    long_token = "трекер" * 2_000  # 12,000 letters: simplemma would take seconds

    assert lemma(long_token, "ru") == long_token
    assert lemma("a" * (MAX_LEMMA_TOKEN_CHARS + 1), "en") == "a" * (MAX_LEMMA_TOKEN_CHARS + 1)
    assert lemma_cache_size() == 0
    lemma("trackers", "en")
    assert lemma_cache_size() == 1


# --- tokens ----------------------------------------------------------------------------------------------


def test_stop_status_is_decided_per_lemma_key() -> None:
    stop = frozenset({"name", "have", "has"})

    assert token_for("names", "en", stop).is_stop  # not in the list itself, but its lemma "name" is
    assert token_for("has", "en", stop).key == "have"
    assert not token_for("trackers", "en", stop).is_stop


def test_stop_word_with_a_non_stop_lemma_keeps_its_own_key() -> None:
    # simplemma reads Portuguese "para" ("for") as "parar" ("to stop"): a different word.
    token = token_for("para", "pt", stop_words("pt"))

    assert token.key == "para"
    assert token.is_stop
