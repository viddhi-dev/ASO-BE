"""Keyword gaps for competitor compare (app/engine/gaps.py)."""

from app.engine.gaps import keyword_gaps

PLAY_COMPETITORS = [
    ("a", {"title": "Sleep Sounds: White Noise", "shortDescription": "Rain sounds for deep sleep"}),
    ("b", {"title": "White Noise Baby Sleep", "shortDescription": "Calm rain and fan sounds"}),
    ("c", {"title": "Relax Melodies", "shortDescription": "Sleep sounds and white noise", "fullDescription": "yoga"}),
]


def _phrases(gaps: list) -> list[str]:  # type: ignore[type-arg]
    return [gap.phrase for gap in gaps]


def test_shared_keywords_without_your_listing() -> None:
    gaps = keyword_gaps("play", "en", PLAY_COMPETITORS, None)
    phrases = _phrases(gaps)

    assert phrases[:3] == ["noise", "sleep", "sounds"]  # used by all 3; 1-word first, then a-z
    white_noise = next(gap for gap in gaps if gap.phrase == "white noise")
    assert white_noise.used_by == 3
    assert white_noise.words == 2
    assert white_noise.app_ids == ("a", "b", "c")
    assert "yoga" not in phrases  # full descriptions are not read for competitors
    assert "relax" not in phrases  # only one app


def test_play_gap_needs_the_phrase_in_your_listing() -> None:
    yours = {"title": "Noise Machine", "fullDescription": "Fall asleep to white rain with sleep sounds."}
    phrases = _phrases(keyword_gaps("play", "en", PLAY_COMPETITORS, yours))

    assert "sleep" not in phrases
    assert "sleep sounds" not in phrases
    assert "noise" not in phrases
    assert "white noise" in phrases  # both words are there, but not as a phrase


def test_app_store_gap_is_covered_by_words_across_fields() -> None:
    competitors = [
        ("1", {"title": "White Noise", "subtitle": "Sleep sounds"}),
        ("2", {"title": "White Noise Pro", "subtitle": "Deep sleep"}),
    ]
    yours = {"title": "Calm", "subtitle": "White rain", "keywordField": "noise,fan"}
    phrases = _phrases(keyword_gaps("appStore", "en", competitors, yours))

    assert "white noise" not in phrases  # Apple combines words from the name, subtitle and keyword field
    assert phrases == ["sleep"]


def test_limit_and_same_app_counted_once() -> None:
    competitors = [("a", {"title": "Sleep Sleep", "shortDescription": "sleep"}), ("b", {"title": "Sleep"})]
    gaps = keyword_gaps("play", "en", competitors, None, limit=1)

    assert len(gaps) == 1
    assert gaps[0].used_by == 2
