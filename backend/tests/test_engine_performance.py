"""Text analysis stays under 300 ms for a 4,000-character description (plan section 11)."""

import random
import statistics
import time
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from app.engine import analyze
from app.engine.lemmatize import clear_lemma_cache

BUDGET_SECONDS = 0.3
RUNS = 5
DESCRIPTION_CHARS = 4_000

_PARAGRAPHS = [
    "Sleep better tonight with Calm Nights, the sleep tracker and relaxation app loved by millions of people.",
    "Fall asleep faster with soothing sleep sounds, white noise, rain sounds and bedtime stories read by "
    "calming voices.",
    "Track your sleep cycles every night: the smart alarm wakes you gently during light sleep, so you start "
    "the day refreshed instead of groggy.",
    "FEATURES\n• Sleep tracker with weekly sleep reports and trends\n• 200+ sleep sounds, white noise and "
    "nature sounds\n• Guided meditation for sleep, stress and anxiety\n• Breathing exercises to relax in minutes",
    "• Snore detection and sleep talk recording\n• Smart alarm clock with gentle wake-up\n• Dark mode and "
    "offline listening",
    "Our guided meditations help you let go of stress, calm racing thoughts and build a healthy bedtime "
    "routine. Start with a 3-minute session or relax with a 45-minute deep sleep journey.",
    "Mix your own soundscape: combine rain, ocean waves, a crackling fireplace and soft piano music, then "
    "set a timer so the sounds fade out once you are asleep.",
    "Kids love our bedtime stories too! Calm Nights includes sleep stories for children, lullabies and "
    "relaxing music that make bedtime easy for the whole family.",
    'WHY PEOPLE LOVE CALM NIGHTS\n"The best sleep app I have tried. I fall asleep in minutes." — Sarah\n'
    '"White noise and the sleep tracker changed my nights." — David',
    "Your sleep data stays private. Calm Nights works with Apple Health and Google Fit, and you can export "
    "your sleep history at any time.",
    "SUBSCRIPTION\nCalm Nights is free to download. Calm Nights Premium unlocks all sleep sounds, every "
    "meditation and advanced sleep tracking. Rated 4.8 by 1,000,000+ users in 2024.",
    "Payment is charged to your account at confirmation of purchase. The subscription renews automatically "
    "unless cancelled at least 24 hours before the end of the current period.",
]


def _description() -> str:
    text = ""
    index = 0
    while len(text) < DESCRIPTION_CHARS:
        text += _PARAGRAPHS[index % len(_PARAGRAPHS)] + "\n\n"
        index += 1
    return text[:DESCRIPTION_CHARS].rsplit(" ", 1)[0]


DESCRIPTION = _description()
TARGETS = ["sleep tracker", "white noise", "sleep sounds", "meditation", "bedtime stories", "smart alarm"]


def _median_seconds(run: Callable[[], object]) -> float:
    run()  # warm-up: loads the language dictionary once per process, as the first real request would
    timings = []
    for _ in range(RUNS):
        clear_lemma_cache()  # every timed run lemmatizes its words from scratch
        start = time.perf_counter()
        run()
        timings.append(time.perf_counter() - start)
    return statistics.median(timings)


def test_description_fixture_is_realistic_size() -> None:
    assert DESCRIPTION_CHARS - 20 <= len(DESCRIPTION) <= DESCRIPTION_CHARS


def test_paste_analysis_is_fast() -> None:
    median = _median_seconds(lambda: analyze(mode="paste", language="en", text=DESCRIPTION, target_keywords=TARGETS))

    assert median < BUDGET_SECONDS, f"median {median * 1000:.0f} ms"


@pytest.mark.parametrize("language", ["ru", "tr"])
def test_one_huge_token_is_fast(language: str) -> None:
    # simplemma's affix search is quadratic in the token length: a 20,000-letter token took 6 s before the
    # length gate in lemmatize.py. Random letters, so no dictionary entry or cache can shortcut it.
    russian = "абвгдежзийклмнопрстуфхцчшщъыьэюя"
    turkish = "abcçdefgğh\N{LATIN SMALL LETTER DOTLESS I}ijklmnoöprsştuüvyz"
    letters = russian if language == "ru" else turkish
    rng = random.Random(language)  # noqa: S311 -- reproducible test data, not security
    token = "".join(rng.choice(letters) for _ in range(20_000))

    median = _median_seconds(lambda: analyze(mode="paste", language=language, text=token))

    assert median < BUDGET_SECONDS, f"median {median * 1000:.0f} ms"


def test_fields_analysis_through_the_api_is_fast(client: TestClient) -> None:
    body = {
        "mode": "fields",
        "store": "play",
        "fields": {
            "title": "Calm Nights: Sleep Tracker",
            "shortDescription": "Sleep sounds, white noise, meditation and a smart alarm for deep sleep.",
            "fullDescription": DESCRIPTION,
        },
        "targetKeywords": TARGETS,
    }

    def run() -> None:
        response = client.post("/api/v1/keyword-density/analyze", json=body)
        assert response.status_code == 200

    median = _median_seconds(run)

    assert median < BUDGET_SECONDS, f"median {median * 1000:.0f} ms"
