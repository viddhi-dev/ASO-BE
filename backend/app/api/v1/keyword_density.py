"""Keyword density endpoints: analyze store fields or pasted text, and publish the input rules for the UI."""

import asyncio

from fastapi import APIRouter, Depends, status

from app.core.config import get_settings
from app.core.rate_limit import rate_limit
from app.engine import analyze
from app.engine.languages import SUPPORTED_LANGUAGES
from app.engine.stores import STORE_FIELDS
from app.engine.thresholds import MIN_WORDS_FOR_DENSITY_JUDGEMENT
from app.schemas.keyword_density import (
    MAX_FIELD_CHARS,
    MAX_PASTE_CHARS,
    MAX_TARGETS,
    InputLimits,
    KeywordDensityAnalyzeRequest,
    KeywordDensityAnalyzeResponse,
    KeywordDensityConfigResponse,
    LanguageOption,
    StoreFieldSpec,
)

router = APIRouter(prefix="/keyword-density", tags=["keyword-density"])

analyze_rate_limit = rate_limit("keyword-density-analyze", lambda: get_settings().rate_limit_analyze_per_min)


@router.post(
    "/analyze",
    summary="Keyword density of store fields or pasted text",
    dependencies=[Depends(analyze_rate_limit)],
    responses={status.HTTP_429_TOO_MANY_REQUESTS: {"description": "RATE_LIMITED, with a Retry-After header"}},
)
async def analyze_keywords(body: KeywordDensityAnalyzeRequest) -> KeywordDensityAnalyzeResponse:
    # CPU-bound (tokenizing, lemmas, n-grams): run off the event loop so other requests keep flowing.
    result = await asyncio.to_thread(
        analyze,
        mode=body.mode,
        language=body.language,
        store=body.store,
        fields=body.fields.provided() if body.fields else None,
        text=body.text,
        target_keywords=body.target_keywords,
        remove_stop_words=body.options.remove_stop_words,
        min_count=body.options.min_count,
        screenshot_captions=body.screenshot_captions,
    )
    return KeywordDensityAnalyzeResponse.model_validate(result, from_attributes=True)


@router.get("/config", summary="Store fields and limits, supported languages and input caps")
async def keyword_density_config() -> KeywordDensityConfigResponse:
    return KeywordDensityConfigResponse(
        stores={
            store: [
                StoreFieldSpec(field=spec.key, label=spec.label, limit=spec.limit, indexed=spec.indexed)
                for spec in specs
            ]
            for store, specs in STORE_FIELDS.items()
        },
        languages=[LanguageOption(code=code, name=name) for code, name in SUPPORTED_LANGUAGES.items()],
        limits=InputLimits(
            max_targets=MAX_TARGETS,
            max_paste_chars=MAX_PASTE_CHARS,
            max_field_chars=MAX_FIELD_CHARS,
            min_words_for_density_check=MIN_WORDS_FOR_DENSITY_JUDGEMENT,
        ),
    )
