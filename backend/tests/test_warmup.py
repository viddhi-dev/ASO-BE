"""Startup loads every language's data, so no request pays for a dictionary load."""

import lzma

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import main
from app.engine.languages import SUPPORTED_LANGUAGES
from app.engine.lemmatize import clear_lemma_cache, lemma
from app.engine.stopwords import stop_words


def test_no_dictionary_is_read_from_disk_after_startup(app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(app):  # runs the lifespan, which warms the engine up
        pass

    def no_disk_reads(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a language dictionary was loaded after startup")

    # simplemma reads its dictionaries with lzma.open; after warm-up nothing may reach it.
    monkeypatch.setattr(lzma, "open", no_disk_reads)
    clear_lemma_cache()

    for language in SUPPORTED_LANGUAGES:
        assert lemma("trackers", language)
        assert stop_words(language) is stop_words(language)


def test_lifespan_warms_the_engine_up(app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(main, "warm_up_engine", lambda: calls.append("warm-up"))

    with TestClient(app):
        assert calls == ["warm-up"]  # before the first request is served
