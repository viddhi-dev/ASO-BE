"""Request and response models for /api/v1/keyword-density. JSON keys are camelCase; Python stays snake_case."""

from collections.abc import Callable
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationInfo, field_validator
from pydantic.alias_generators import to_camel
from pydantic_core import PydanticCustomError

from app.engine.languages import DEFAULT_LANGUAGE, PLANNED_LANGUAGES, SUPPORTED_LANGUAGES
from app.engine.normalize import fold, normalize_text
from app.engine.results import Mode, ScoreStatus, Severity, WarningCode, WasteCode
from app.engine.stores import STORE_NAMES, FieldStatus, Store, field_keys
from app.engine.thresholds import TargetStatus
from app.engine.tokenize import tokenize

# Server-side input caps; GET /keyword-density/config publishes the first three to the UI (with the
# minimum word count for density checks from engine/thresholds.py).
MAX_TARGETS = 10
MAX_PASTE_CHARS = 20_000
MAX_FIELD_CHARS = 10_000
MAX_TARGET_CHARS = 50
MAX_MIN_COUNT = 10
# NFKC can expand one code point a lot (U+FDFA becomes 18 characters), so the caps above, counted on the raw
# text, also apply (with this much slack) to the normalized text the engine reads.
MAX_NORMALIZED_GROWTH = 2
# Longest language code echoed back in an error message (ISO 639-1 is 2; "pt-br" style tags are 5).
MAX_LANGUAGE_CODE_CHARS = 8


class CamelModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, serialize_by_alias=True)


class StrictCamelModel(CamelModel):
    """Request models: an unknown key is a client bug, so it is rejected (422) instead of ignored."""

    model_config = ConfigDict(extra="forbid")


# --- Request ---------------------------------------------------------------------------------------------


def _normalized_length_cap(max_chars: int) -> Callable[[str], str]:
    limit = max_chars * MAX_NORMALIZED_GROWTH

    def check(value: str) -> str:
        if len(normalize_text(value)) > limit:
            raise PydanticCustomError("too_long_normalized", "Text is too long after Unicode normalization")
        return value

    return check


FieldText = Annotated[str, Field(max_length=MAX_FIELD_CHARS), AfterValidator(_normalized_length_cap(MAX_FIELD_CHARS))]
PasteText = Annotated[
    str, Field(min_length=1, max_length=MAX_PASTE_CHARS), AfterValidator(_normalized_length_cap(MAX_PASTE_CHARS))
]


def _clean_target(value: str) -> str:
    cleaned = " ".join(value.split())
    if not 1 <= len(cleaned) <= MAX_TARGET_CHARS:
        raise PydanticCustomError(
            "target_keyword_length",
            "Each target keyword must be 1 to {max_chars} characters",
            {"max_chars": MAX_TARGET_CHARS},
        )
    if not tokenize(normalize_text(cleaned)):
        raise PydanticCustomError("target_keyword_no_words", "A target keyword needs at least one letter or number")
    return cleaned


TargetKeyword = Annotated[str, AfterValidator(_clean_target)]

# Screenshot captions for the score (plan section 22.5): one per screenshot, in store order.
MAX_SCREENSHOT_CAPTIONS = 10
MAX_CAPTION_CHARS = 500
ScreenshotCaptions = Annotated[
    list[Annotated[str, Field(max_length=MAX_CAPTION_CHARS)]], Field(max_length=MAX_SCREENSHOT_CAPTIONS)
]


class StoreFieldsInput(StrictCamelModel):
    """Listing fields. Which keys are allowed depends on the store (checked by the request model)."""

    title: FieldText | None = None
    subtitle: FieldText | None = None
    short_description: FieldText | None = None
    keyword_field: FieldText | None = None
    promotional_text: FieldText | None = None
    full_description: FieldText | None = None

    def provided(self) -> dict[str, str]:
        """Fields that were sent, keyed by their API name (e.g. "shortDescription")."""
        return self.model_dump(exclude_none=True, by_alias=True)


class AnalyzeOptions(StrictCamelModel):
    remove_stop_words: bool = True
    min_count: int = Field(default=1, ge=1, le=MAX_MIN_COUNT)


class KeywordDensityAnalyzeRequest(StrictCamelModel):
    # Field order matters: the validators below read mode and store from the fields declared before them.
    mode: Mode
    store: Store | None = Field(default=None, validate_default=True)
    language: str = DEFAULT_LANGUAGE
    fields: StoreFieldsInput | None = Field(default=None, validate_default=True)
    text: PasteText | None = Field(default=None, validate_default=True)
    target_keywords: list[TargetKeyword] = Field(default_factory=list, max_length=MAX_TARGETS)
    options: AnalyzeOptions = Field(default_factory=AnalyzeOptions)
    screenshot_captions: ScreenshotCaptions | None = Field(
        default=None, description="Fields mode: screenshot captions in store order, for the App Store score (v2)"
    )

    @field_validator("screenshot_captions")
    @classmethod
    def _captions_need_fields_mode(cls, value: list[str] | None, info: ValidationInfo) -> list[str] | None:
        if value is not None and info.data.get("mode") == "paste":
            raise PydanticCustomError("captions_not_allowed", "screenshotCaptions are only allowed in fields mode")
        return value

    @field_validator("store")
    @classmethod
    def _store_required_for_fields(cls, value: Store | None, info: ValidationInfo) -> Store | None:
        if value is None and info.data.get("mode") == "fields":
            raise PydanticCustomError("store_required", "store is required in fields mode")
        return value

    @field_validator("language", mode="before")
    @classmethod
    def _supported_language(cls, value: object) -> object:
        if not isinstance(value, str):
            return value  # the str type check reports it
        code = value.strip().lower()
        if len(code) > MAX_LANGUAGE_CODE_CHARS:  # never echo a huge value back in the error message
            raise PydanticCustomError("language_unsupported", "Unsupported language")
        if code in SUPPORTED_LANGUAGES:
            return code
        if code in PLANNED_LANGUAGES:
            raise PydanticCustomError(
                "language_not_supported_yet", "Language '{language}' is not supported yet", {"language": code}
            )
        raise PydanticCustomError("language_unsupported", "Unsupported language '{language}'", {"language": code})

    @field_validator("fields")
    @classmethod
    def _fields_match_mode_and_store(
        cls, value: StoreFieldsInput | None, info: ValidationInfo
    ) -> StoreFieldsInput | None:
        mode = info.data.get("mode")
        if mode == "paste":
            if value is not None:
                raise PydanticCustomError("fields_not_allowed", "fields are only allowed in fields mode")
            return value
        if mode != "fields":
            return value  # mode itself is invalid and already reported
        if value is None:
            raise PydanticCustomError("fields_required", "fields are required in fields mode")
        provided = value.provided()
        store = info.data.get("store")
        if store is not None:
            invalid = sorted(set(provided) - set(field_keys(store)))
            if invalid:
                raise PydanticCustomError(
                    "field_not_in_store",
                    "Not a field in {store_name}: {invalid}",
                    {"store": store, "store_name": STORE_NAMES[store], "invalid": ", ".join(invalid)},
                )
        if not any(text.strip() for text in provided.values()):
            raise PydanticCustomError("fields_empty", "At least one field must contain text")
        return value

    @field_validator("text")
    @classmethod
    def _text_matches_mode(cls, value: str | None, info: ValidationInfo) -> str | None:
        mode = info.data.get("mode")
        if mode == "fields" and value is not None:
            raise PydanticCustomError("text_not_allowed", "text is only allowed in paste mode")
        if mode == "paste":
            if value is None:
                raise PydanticCustomError("text_required", "text is required in paste mode")
            if not value.strip():
                raise PydanticCustomError("text_blank", "text must contain more than whitespace")
        return value

    @field_validator("target_keywords")
    @classmethod
    def _dedupe_targets(cls, value: list[str], info: ValidationInfo) -> list[str]:
        return unique_targets(value, info.data.get("language", DEFAULT_LANGUAGE))


def unique_targets(keywords: list[str], language: str) -> list[str]:
    """Drop case-insensitive repeats (with the language's case rules), keeping the first spelling."""
    seen: set[str] = set()
    unique: list[str] = []
    for keyword in keywords:
        folded = fold(normalize_text(keyword, language))
        if folded not in seen:
            seen.add(folded)
            unique.append(keyword)
    return unique


# --- Response --------------------------------------------------------------------------------------------


class TextStats(CamelModel):
    total_words: int
    unique_words: int
    characters: int
    characters_no_spaces: int
    sentences: int
    stop_words_removed: int


class FieldStat(CamelModel):
    field: str
    label: str
    length: int
    limit: int
    status: FieldStatus
    indexed: bool
    words: int


class KeywordStat(CamelModel):
    phrase: str
    count: int
    density: float = Field(description="Percent of all words, 2 decimals")
    fields: dict[str, int] = Field(description="Count per field key, only fields where it occurs; {} in paste mode")


class KeywordTables(CamelModel):
    one: list[KeywordStat] = Field(alias="1")
    two: list[KeywordStat] = Field(alias="2")
    three: list[KeywordStat] = Field(alias="3")


class TargetKeywordStat(CamelModel):
    keyword: str
    count: int
    density: float
    fields: dict[str, int]
    status: TargetStatus


class DensityWarning(CamelModel):
    code: WarningCode
    severity: Severity
    message: str
    keyword: str | None = Field(default=None, exclude_if=lambda value: value is None)
    field: str | None = Field(default=None, exclude_if=lambda value: value is None)


class ScoreItem(CamelModel):
    id: str
    label: str
    points: float
    max: int
    status: ScoreStatus
    message: str


class ScoreFix(CamelModel):
    item: str = Field(description="ScoreItem id")
    priority: Severity
    points_lost: float = Field(description="0 for a fix that only asks for missing input")
    message: str


class AsoScore(CamelModel):
    version: str = Field(description="Score rules version; changes when weights change")
    total: int = Field(description="0-100: earned / checkedMax * 100, rounded")
    earned: float
    checked_max: int = Field(description="Max points of the items that could be checked")
    max_points: int
    primary_keyword: str | None = Field(description="The first target keyword, or null without targets")
    items: list[ScoreItem]
    fixes: list[ScoreFix] = Field(description="High priority first, then by points lost")


class WasteIssue(CamelModel):
    code: WasteCode
    severity: Severity
    message: str
    word: str | None
    wasted_chars: int


class WasteCheck(CamelModel):
    wasted_chars: int
    keyword_field_chars: int
    issues: list[WasteIssue]


class KeywordDensityAnalyzeResponse(CamelModel):
    language: str
    store: Store | None
    mode: Mode
    stats: TextStats
    fields: list[FieldStat]
    keywords: KeywordTables
    targets: list[TargetKeywordStat]
    warnings: list[DensityWarning]
    score: AsoScore | None = Field(description="Fields mode only")
    waste_check: WasteCheck | None = Field(description="App Store fields mode only")


class StoreFieldSpec(CamelModel):
    field: str
    label: str
    limit: int
    indexed: bool


class LanguageOption(CamelModel):
    code: str
    name: str


class InputLimits(CamelModel):
    max_targets: int
    max_paste_chars: int
    max_field_chars: int
    min_words_for_density_check: int = Field(
        description="Below this many words, density is not judged (no stuffing or high-density warnings)"
    )


class KeywordDensityConfigResponse(CamelModel):
    stores: dict[Store, list[StoreFieldSpec]]
    languages: list[LanguageOption]
    limits: InputLimits
