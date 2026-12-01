"""Request and response models for the Tool 1 app audit and competitor compare (plan section 21). camelCase JSON."""

from pydantic import Field, ValidationInfo, field_validator
from pydantic_core import PydanticCustomError

from app.engine.stores import STORE_NAMES, field_keys
from app.fetchers.base import StoreName
from app.fetchers.countries import DEFAULT_COUNTRY, DEFAULT_LANG
from app.schemas.apps import MAX_INPUT_CHARS, AppSummary, Country, Lang
from app.schemas.keyword_density import (
    MAX_TARGETS,
    CamelModel,
    FieldText,
    KeywordDensityAnalyzeResponse,
    ScreenshotCaptions,
    StoreFieldsInput,
    StrictCamelModel,
    TargetKeyword,
    unique_targets,
)

MAX_APP_ID_CHARS = 200


class AppAuditRequest(StrictCamelModel):
    input: str = Field(min_length=1, max_length=MAX_INPUT_CHARS, description="Store link, App Store ID or bundle ID")
    store: StoreName | None = Field(default=None, description="Required when input is not a link")
    country: Country = DEFAULT_COUNTRY
    language: Lang = DEFAULT_LANG
    target_keywords: list[TargetKeyword] = Field(default_factory=list, max_length=MAX_TARGETS)
    keyword_field: FieldText | None = Field(
        default=None, description="App Store only: the private 100-character keyword field, typed by the user"
    )
    screenshot_captions: ScreenshotCaptions | None = Field(
        default=None, description="Screenshot captions in store order, for the App Store score (v2)"
    )

    @field_validator("target_keywords")
    @classmethod
    def _dedupe_targets(cls, value: list[str], info: ValidationInfo) -> list[str]:
        return unique_targets(value, info.data.get("language", DEFAULT_LANG))


class AuditedApp(AppSummary):
    country: str
    genre: str | None


class AppAuditResponse(CamelModel):
    app: AuditedApp
    fields: dict[str, str] = Field(description="The listing text that was analyzed, by store field key")
    subtitle_found: bool | None = Field(
        description="App Store: false when the subtitle could not be read from the listing page; null for Play"
    )
    analysis: KeywordDensityAnalyzeResponse


class CompareRequest(StrictCamelModel):
    # Field order matters: the fields validator reads store.
    store: StoreName
    country: Country = DEFAULT_COUNTRY
    language: Lang = DEFAULT_LANG
    keyword: TargetKeyword
    fields: StoreFieldsInput | None = Field(default=None, description="Your listing, to find keyword gaps")
    exclude_app_id: str | None = Field(
        default=None, min_length=1, max_length=MAX_APP_ID_CHARS, description="Your own app, left out of the top 5"
    )

    @field_validator("fields")
    @classmethod
    def _fields_match_store(cls, value: StoreFieldsInput | None, info: ValidationInfo) -> StoreFieldsInput | None:
        store = info.data.get("store")
        if value is None or store is None:
            return value
        invalid = sorted(set(value.provided()) - set(field_keys(store)))
        if invalid:
            raise PydanticCustomError(
                "field_not_in_store",
                "Not a field in {store_name}: {invalid}",
                {"store": store, "store_name": STORE_NAMES[store], "invalid": ", ".join(invalid)},
            )
        return value


class CompetitorPlacement(CamelModel):
    field: str
    label: str
    found: bool


class Competitor(CamelModel):
    rank: int = Field(description="1-based position in the store search for the keyword")
    app: AppSummary
    fields: dict[str, str] = Field(description="Indexed short fields: title + subtitle, or title + short description")
    placement: list[CompetitorPlacement] = Field(description="Whether the keyword is in each short field")
    description_count: int = Field(description="Times the keyword appears in the full description")
    score: int = Field(description="ASO Text Score with the keyword as the primary keyword")
    subtitle_found: bool | None = Field(description="App Store: whether the subtitle could be read; null for Play")


class KeywordGap(CamelModel):
    phrase: str
    words: int
    used_by: int
    app_ids: list[str]


class CompareResponse(CamelModel):
    keyword: str
    store: StoreName
    country: str
    language: str
    competitors: list[Competitor]
    skipped: int = Field(description="Top apps left out because their listing could not be loaded")
    gaps: list[KeywordGap] = Field(description="Keywords at least 2 competitors use in short fields that you do not")
