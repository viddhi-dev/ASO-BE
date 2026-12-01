"""Loads every language's lemma dictionary and stop word set once, at startup.

Lazy loading let any client make a request pay 0.4-1.4 s for a dictionary and grow the process by up to
850 MB in the middle of traffic. Loading it all at boot makes latency and memory predictable.
"""

from app.engine.languages import SUPPORTED_LANGUAGES
from app.engine.lemmatize import preload_lemmatizers
from app.engine.stopwords import stop_words


def warm_up_engine() -> None:
    """Blocking (about 4 s): call it from a thread."""
    preload_lemmatizers()
    for language in SUPPORTED_LANGUAGES:
        stop_words(language)
