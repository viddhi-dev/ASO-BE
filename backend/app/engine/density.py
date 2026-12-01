"""Keyword density analysis: fields or pasted text in; counts, densities, field limits, targets, warnings out."""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from app.engine.languages import is_supported
from app.engine.ngrams import NGRAM_SIZES, Token, has_stop_edge, ngrams, token_for
from app.engine.normalize import lower_text, nfc_length, non_space_length, prepare_text
from app.engine.results import (
    AnalysisResult,
    DensityWarning,
    FieldStat,
    KeywordStat,
    KeywordTables,
    Mode,
    TextsAnalysisResult,
    TextStats,
)
from app.engine.score import score_listing
from app.engine.stopwords import stop_words
from app.engine.stores import KEYWORD_FIELD, STORE_FIELDS, Store, field_status
from app.engine.targets import PhraseKey, analyze_targets, density_percent
from app.engine.thresholds import MAX_PHRASES_PER_TABLE, density_level
from app.engine.tokenize import split_phrases, split_sentences, tokenize
from app.engine.warnings import FlaggedPhrase, density_warning, field_warnings, sort_by_severity, target_warnings
from app.engine.waste import waste_check


@dataclass(frozen=True, slots=True)
class _Source:
    field: str | None  # None in paste mode
    raw: str
    segments: list[list[Token]]  # only segments that hold words
    sentences: int


@dataclass(slots=True)
class _Tally:
    count: int = 0
    fields: Counter[str] = field(default_factory=Counter)
    surfaces: Counter[str] = field(default_factory=Counter)

    def add(self, surface: str, field_key: str | None) -> None:
        self.count += 1
        self.surfaces[surface] += 1
        if field_key is not None:
            self.fields[field_key] += 1

    def display(self) -> str:
        """Most frequent surface form; ties go to the alphabetically first one."""
        return min(self.surfaces.items(), key=lambda item: (-item[1], item[0]))[0]


@dataclass(slots=True)
class _PhraseCounts:
    every: _Tally = field(default_factory=_Tally)  # all occurrences
    content: _Tally | None = None  # occurrences that do not start or end with a stop word


def _read_source(field_key: str | None, raw: str, language: str, stop: frozenset[str]) -> _Source:
    # Segment before lower-casing: "habits.Build" ends a sentence only because of the capital letter.
    keyword_field = field_key == KEYWORD_FIELD
    segments: list[list[Token]] = []
    sentences = 0
    for sentence in split_sentences(prepare_text(raw)):
        has_words = False
        for piece in split_phrases(sentence, keyword_field=keyword_field):
            tokens = [token_for(word, language, stop) for word in tokenize(lower_text(piece, language))]
            if tokens:
                has_words = True
                segments.append(tokens)
        sentences += has_words  # phrase separators (commas, colons, dashes) do not end a sentence
    return _Source(field_key, raw, segments, sentences)


def _count_phrases(sources: Iterable[_Source]) -> dict[int, dict[PhraseKey, _PhraseCounts]]:
    phrases: dict[int, dict[PhraseKey, _PhraseCounts]] = {n: {} for n in NGRAM_SIZES}
    for source in sources:
        for tokens in source.segments:
            for n in NGRAM_SIZES:
                table = phrases[n]
                for gram in ngrams(tokens, n):
                    key = tuple(token.key for token in gram)
                    counts = table.get(key)
                    if counts is None:
                        counts = table[key] = _PhraseCounts()
                    surface = " ".join(token.surface for token in gram)
                    counts.every.add(surface, source.field)
                    if not has_stop_edge(gram):
                        if counts.content is None:
                            counts.content = _Tally()
                        counts.content.add(surface, source.field)
    return phrases


def _table(
    phrases: Mapping[PhraseKey, _PhraseCounts], *, content_only: bool, min_count: int, total_words: int
) -> list[KeywordStat]:
    rows: list[KeywordStat] = []
    for counts in phrases.values():
        tally = counts.content if content_only else counts.every
        if tally is None or tally.count < min_count:
            continue
        rows.append(
            KeywordStat(tally.display(), tally.count, density_percent(tally.count, total_words), dict(tally.fields))
        )
    rows.sort(key=lambda row: (-row.count, row.phrase))
    return rows[:MAX_PHRASES_PER_TABLE]


def _flag_phrases(
    phrases: Mapping[int, Mapping[PhraseKey, _PhraseCounts]], total_words: int
) -> dict[PhraseKey, FlaggedPhrase]:
    """High-density and stuffing phrases. Stop-word phrases never count, whatever the removeStopWords option."""
    flagged: dict[PhraseKey, FlaggedPhrase] = {}
    for table in phrases.values():
        for key, counts in table.items():
            if counts.content is None:
                continue
            density = density_percent(counts.content.count, total_words)
            level = density_level(density, counts.content.count, total_words)
            if level is not None:
                flagged[key] = FlaggedPhrase(counts.content.display(), counts.content.count, density, level)
    return flagged


def _field_stats(store: Store, fields: Mapping[str, str], sources: Sequence[_Source]) -> list[FieldStat]:
    words = Counter[str]()
    for source in sources:
        if source.field is not None:
            words[source.field] += sum(len(tokens) for tokens in source.segments)
    stats: list[FieldStat] = []
    for spec in STORE_FIELDS[store]:
        # The stores trim leading and trailing spaces, so a blank field is empty, not "ok".
        length = nfc_length((fields.get(spec.key) or "").strip())
        status = field_status(length, spec.limit)
        stats.append(FieldStat(spec.key, spec.label, length, spec.limit, status, spec.indexed, words[spec.key]))
    return stats


def screenshot_hits(captions: Sequence[str], language: str, keywords: Sequence[str]) -> dict[str, list[int]]:
    """Target keyword -> 1-based screenshots whose caption holds it (same matching as the listing: lemmas)."""
    texts = {f"screenshot{index}": caption for index, caption in enumerate(captions, start=1) if caption.strip()}
    if not texts or not keywords:
        return {keyword: [] for keyword in keywords}
    result = analyze_texts(texts, language=language, target_keywords=keywords)
    return {
        target.keyword: sorted(int(name.removeprefix("screenshot")) for name, count in target.fields.items() if count)
        for target in result.targets
    }


def analyze(
    *,
    mode: Mode,
    language: str,
    store: Store | None = None,
    fields: Mapping[str, str] | None = None,
    text: str | None = None,
    target_keywords: Sequence[str] = (),
    remove_stop_words: bool = True,
    min_count: int = 1,
    screenshot_captions: Sequence[str] | None = None,
) -> AnalysisResult:
    """Analyze store fields (mode "fields") or one pasted text (mode "paste"). Pure: no I/O.

    screenshot_captions: the listing's screenshot captions in store order (fields mode). They are not part of the
    density counts; the App Store score uses them for its screenshot item (plan section 22.5).
    Inputs are expected to be validated by the API schema; impossible combinations raise ValueError.
    """
    if not is_supported(language):
        raise ValueError(f"Unsupported language: {language!r}")
    stop = stop_words(language)

    listing: tuple[Store, Mapping[str, str]] | None = None  # fields mode only
    if mode == "fields":
        if store is None or fields is None:
            raise ValueError("Fields mode needs a store and fields")
        unknown = set(fields) - {spec.key for spec in STORE_FIELDS[store]}
        if unknown:
            raise ValueError(f"Fields not valid for {store}: {sorted(unknown)}")
        listing = (store, fields)
        raw_sources = [(spec.key, fields[spec.key]) for spec in STORE_FIELDS[store] if fields.get(spec.key)]
    else:
        if text is None:
            raise ValueError("Paste mode needs text")
        raw_sources = [(None, text)]
    sources = [_read_source(field_key, raw, language, stop) for field_key, raw in raw_sources]

    tokens = [token for source in sources for segment in source.segments for token in segment]
    total_words = len(tokens)
    stats = TextStats(
        total_words=total_words,
        unique_words=len({token.key for token in tokens}),
        characters=sum(nfc_length(source.raw) for source in sources),
        characters_no_spaces=sum(non_space_length(source.raw) for source in sources),
        sentences=sum(source.sentences for source in sources),
        stop_words_removed=sum(1 for token in tokens if token.is_stop) if remove_stop_words else 0,
    )

    phrases = _count_phrases(sources)
    one, two, three = (
        _table(phrases[n], content_only=remove_stop_words, min_count=min_count, total_words=total_words)
        for n in NGRAM_SIZES
    )

    field_stats = _field_stats(*listing, sources) if listing else []
    targets = analyze_targets(
        target_keywords,
        [(source.field, segment) for source in sources for segment in source.segments],
        language=language,
        stop=stop,
        total_words=total_words,
        app_store=listing is not None and listing[0] == "appStore",
    )

    flagged = _flag_phrases(phrases, total_words)
    for key, target in targets:  # targets longer than 3 words, or not in the tables, are judged by the same rule
        level = density_level(target.density, target.count, total_words)
        if level is not None and key not in flagged:
            flagged[key] = FlaggedPhrase(target.keyword, target.count, target.density, level)
    density_flags = sorted(flagged.values(), key=lambda item: (-item.density, item.phrase))

    warnings: list[DensityWarning] = []
    if listing:
        warnings += field_warnings(listing[0], field_stats)
    warnings += target_warnings(target for _, target in targets)
    warnings += [density_warning(item) for item in density_flags]

    score = waste = None
    if listing:
        listing_store, listing_fields = listing
        if listing_store == "appStore":
            waste = waste_check(listing_fields, _segments_by_field(sources))
        hits = (
            screenshot_hits(screenshot_captions, language, [target.keyword for _, target in targets])
            if screenshot_captions is not None and listing_store == "appStore"
            else None
        )
        score = score_listing(
            listing_store, field_stats, [target for _, target in targets], warnings, waste=waste, screenshot_hits=hits
        )

    return AnalysisResult(
        language=language,
        store=store,
        mode=mode,
        stats=stats,
        keywords=KeywordTables(one=one, two=two, three=three),
        fields=field_stats,
        targets=[target for _, target in targets],
        warnings=sort_by_severity(warnings),
        score=score,
        waste_check=waste,
    )


def _segments_by_field(sources: Sequence[_Source]) -> dict[str, list[list[Token]]]:
    return {source.field: source.segments for source in sources if source.field is not None}


def read_fields(fields: Mapping[str, str], language: str) -> dict[str, list[list[Token]]]:
    """The engine's segments (lemma-keyed tokens) of each non-empty field, for cross-listing comparisons."""
    if not is_supported(language):
        raise ValueError(f"Unsupported language: {language!r}")
    stop = stop_words(language)
    return _segments_by_field([_read_source(key, raw, language, stop) for key, raw in fields.items() if raw])


def _text_stats(sources: Sequence[_Source], *, remove_stop_words: bool) -> TextStats:
    tokens = [token for source in sources for segment in source.segments for token in segment]
    return TextStats(
        total_words=len(tokens),
        unique_words=len({token.key for token in tokens}),
        characters=sum(nfc_length(source.raw) for source in sources),
        characters_no_spaces=sum(non_space_length(source.raw) for source in sources),
        sentences=sum(source.sentences for source in sources),
        stop_words_removed=sum(1 for token in tokens if token.is_stop) if remove_stop_words else 0,
    )


def analyze_texts(
    texts: Mapping[str, str],
    *,
    language: str,
    target_keywords: Sequence[str] = (),
    remove_stop_words: bool = True,
    min_count: int = 1,
) -> TextsAnalysisResult:
    """Keyword tables and target counts for any named texts (Tool 2: "screenshot1".."screenshot10").

    The same counting rules as analyze(): phrases never cross texts or sentences, and per-phrase "fields"
    counts are keyed by the text names. No store rules: no field limits, placement or density warnings.
    """
    if not is_supported(language):
        raise ValueError(f"Unsupported language: {language!r}")
    stop = stop_words(language)
    sources = [_read_source(name, raw, language, stop) for name, raw in texts.items() if raw.strip()]
    stats = _text_stats(sources, remove_stop_words=remove_stop_words)
    phrases = _count_phrases(sources)
    one, two, three = (
        _table(phrases[n], content_only=remove_stop_words, min_count=min_count, total_words=stats.total_words)
        for n in NGRAM_SIZES
    )
    targets = analyze_targets(
        target_keywords,
        [(source.field, segment) for source in sources for segment in source.segments],
        language=language,
        stop=stop,
        total_words=stats.total_words,
        app_store=False,
    )
    return TextsAnalysisResult(
        language=language,
        stats=stats,
        keywords=KeywordTables(one=one, two=two, three=three),
        targets=[target for _, target in targets],
    )
