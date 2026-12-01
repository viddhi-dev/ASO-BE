"""Per-language stop word sets from stopwords-iso, normalized like analyzed tokens."""

from functools import cache

import stopwordsiso

from app.engine.lemmatize import lemma
from app.engine.normalize import fold, normalize_text
from app.engine.tokenize import tokenize

# stopwords-iso is built for general text search and lists words that are real app store search terms
# ("free", "new", "best", "tv", "web", "call recorder", "find my phone", "home workout"). These stay keywords.
# One entry per Phase 1 language that needs it, lower-cased; every stop-list form with the same lemma is kept
# too ("works" with "work", "дни" with "день"). Dutch, French and Hindi lists hardly touch such words.
ASO_KEYWORDS_KEPT: dict[str, frozenset[str]] = {
    "en": frozenset(
        {"back", "best", "big", "call", "date", "face", "find", "free", "full", "game", "games", "great", "group"}
        | {"help", "high", "home", "information", "line", "name", "new", "number", "old", "online", "open", "order"}
        | {"orders", "page", "place", "play", "point", "problem", "research", "room", "run", "show", "side", "site"}
        | {"small", "system", "test", "thing", "things", "today", "top", "tv", "value", "web", "word", "words"}
        | {"work", "world", "year", "years"}
    ),
    "es": frozenset(
        {"mejor", "mejores", "nuevo", "nueva", "nuevos", "nuevas", "tiempo", "trabajo", "día", "días", "hora", "horas"}
    ),
    "pt": frozenset(
        {"melhor", "novo", "nova", "novos", "novas", "tempo", "trabalho", "dia", "dias", "hora", "horas", "ano", "anos"}
    ),
    "fr": frozenset({"nouveau", "nouveaux", "nouvelle", "nouvelles"}),
    "de": frozenset(
        {"neu", "neue", "neuen", "neuer", "neues", "zeit", "tag", "tage", "gut", "gute", "guten", "beste", "besten"}
        | {"jahr", "jahre"}
    ),
    "it": frozenset({"nuovo", "nuova", "nuovi", "nuove", "tempo", "giorno", "giorni", "mondo", "vita", "anno", "anni"}),
    "ru": frozenset(
        {"новый", "новая", "новое", "новые", "время", "день", "дни", "деньги", "дом", "жизнь", "работа", "мир"}
        | {"год", "вода", "дорога"}
    ),
    "tr": frozenset({"en", "iyi", "iş"}),  # "en iyi" = best
    "id": frozenset({"baru", "hari", "waktu", "tahun"}),
    "hi": frozenset({"घर"}),
    "ar": frozenset({"يوم", "سنة"}),
}


@cache
def stop_words(language: str) -> frozenset[str]:
    """Stop words for a language (folded), empty when stopwords-iso has none.

    Entries go through the same normalization as the text, so diacritics and apostrophe variants match.
    Numbers are dropped from the list ("10" is in the English one): numbers are kept as keywords.
    """
    if not stopwordsiso.has_lang(language):
        return frozenset()
    kept = {fold(normalize_text(word, language)) for word in ASO_KEYWORDS_KEPT.get(language, frozenset())}
    kept_lemmas = {lemma(word, language) for word in kept}
    words: set[str] = set()
    for entry in stopwordsiso.stopwords(language):
        tokens = tokenize(normalize_text(entry, language))
        if len(tokens) != 1 or tokens[0].isdigit():
            continue
        word = fold(tokens[0])
        if word not in kept and lemma(tokens[0], language) not in kept_lemmas:
            words.add(word)
    return frozenset(words)
