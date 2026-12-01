"""AI rewrite of one listing field (plan section 22.2): ask, check the answer with the keyword engine, ask once
more with the problem named, then enforce the limit."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.ai.base import AIError
from app.ai.prompts import RewriteBrief, rewrite_request
from app.ai.service import AIService
from app.engine import analyze
from app.engine.results import AnalysisResult, DensityWarning
from app.engine.stores import STORE_FIELDS, Store

# Characters a cut text should not end on.
TRAILING_PUNCTUATION = " ,;:-\u2013\u2014/&("  # en and em dash included
# A whole answer wrapped in one of these pairs is unwrapped (straight and typographic double quotes).
QUOTE_PAIRS = {'"': '"', "'": "'", "“": "”"}


def field_spec(store: Store, field: str) -> tuple[str, int]:
    """(label, limit) of a store field."""
    spec = next(spec for spec in STORE_FIELDS[store] if spec.key == field)
    return spec.label, spec.limit


def clean_answer(answer: dict[str, object]) -> str:
    text = answer.get("text")
    if not isinstance(text, str):
        raise AIError("The AI answer has no text")
    text = text.replace("\r\n", "\n").strip()
    if len(text) >= 2 and QUOTE_PAIRS.get(text[0]) == text[-1]:
        text = text[1:-1].strip()
    return text


def cut_to_limit(text: str, limit: int) -> str:
    """The text cut at the last word boundary that fits the limit."""
    if len(text) <= limit:
        return text
    head = text[: limit + 1]
    cut = head.rsplit(None, 1)[0] if " " in head or "\n" in head else text[:limit]
    cut = cut[:limit].rstrip(TRAILING_PUNCTUATION)
    return cut or text[:limit]


def _field_analysis(brief: RewriteBrief, text: str) -> AnalysisResult:
    return analyze(
        mode="fields",
        language=brief.language,
        store=brief.store,
        fields={brief.field: text},
        target_keywords=(brief.main_keyword, *brief.secondary_keywords),
    )


def problem_with(brief: RewriteBrief, text: str, analysis: AnalysisResult) -> str | None:
    """What is wrong with an answer, in words the model can act on; None when it is fine."""
    if not text:
        return "It was empty."
    if len(text) > brief.limit:
        return f"It has {len(text)} characters; the hard limit is {brief.limit}. Make it shorter."
    main = next((t for t in analysis.targets if t.keyword == brief.main_keyword), None)
    if main is not None and main.count == 0:
        return f'It does not use the main keyword "{brief.main_keyword}". Use it exactly once or more.'
    stuffed = [w for w in analysis.warnings if w.code == "KEYWORD_STUFFING"]
    if stuffed:
        return f"{stuffed[0].message} Keep every word under 5% of the words."
    return None


@dataclass(frozen=True, slots=True)
class RewriteOutcome:
    text: str
    listing: AnalysisResult  # the whole listing with the new text (targets for the response)
    warnings: list[DensityWarning]  # density warnings of the new text in its own field


async def rewrite_field(service: AIService, brief: RewriteBrief, listing: Mapping[str, str]) -> RewriteOutcome:
    """Rewrite brief.field. One retry when the first answer breaks a rule; then the limit is enforced by a cut."""
    text = clean_answer(await service.generate_json(rewrite_request(brief)))
    analysis = await asyncio.to_thread(_field_analysis, brief, text)
    problem = problem_with(brief, text, analysis)
    if problem:
        retry = clean_answer(await service.generate_json(rewrite_request(brief, problem=problem, previous=text)))
        if retry:
            text = retry
    text = cut_to_limit(text, brief.limit)
    analysis = await asyncio.to_thread(_field_analysis, brief, text)
    full = {**listing, brief.field: text}
    listing_analysis = await asyncio.to_thread(
        analyze,
        mode="fields",
        language=brief.language,
        store=brief.store,
        fields=full,
        target_keywords=(brief.main_keyword, *brief.secondary_keywords),
    )
    field_warnings = [w for w in analysis.warnings if w.code in {"KEYWORD_STUFFING", "HIGH_DENSITY"}]
    return RewriteOutcome(text=text, listing=listing_analysis, warnings=field_warnings)


def brief_for(
    *,
    store: Store,
    language: str,
    field: str,
    text: str,
    targets: Sequence[str],
    listing: Mapping[str, str],
) -> RewriteBrief:
    label, limit = field_spec(store, field)
    labels = {spec.key: spec.label for spec in STORE_FIELDS[store]}
    context = tuple((labels[key], value) for key, value in listing.items() if key != field and key in labels)
    return RewriteBrief(
        store=store,
        field=field,
        field_label=label,
        limit=limit,
        language=language,
        text=text,
        main_keyword=targets[0],
        secondary_keywords=tuple(targets[1:]),
        context=context,
    )
