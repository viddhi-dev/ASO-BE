"""Request and response models for the AI endpoints (plan sections 22.1 and 22.2). camelCase JSON."""

from pydantic import Field, ValidationInfo, field_validator
from pydantic_core import PydanticCustomError

from app.engine.stores import STORE_NAMES, Store, field_keys
from app.fetchers.countries import DEFAULT_LANG
from app.schemas.apps import Lang
from app.schemas.keyword_density import (
    MAX_TARGETS,
    CamelModel,
    DensityWarning,
    FieldText,
    StoreFieldsInput,
    StrictCamelModel,
    TargetKeyword,
    TargetKeywordStat,
    unique_targets,
)

# Fields the AI may rewrite, per store (plan section 22.2).
REWRITE_FIELDS: dict[Store, tuple[str, ...]] = {
    "play": ("shortDescription", "fullDescription"),
    "appStore": ("subtitle", "fullDescription"),
}


class AiStatusResponse(CamelModel):
    rewrite: bool = Field(description="POST /ai/rewrite is available")
    vision_fallback: bool = Field(description="Tool 2 re-reads weak screenshots with AI")


class RewriteRequest(StrictCamelModel):
    # Field order matters: the validators read store and language from the fields declared before them.
    store: Store
    language: Lang = DEFAULT_LANG
    field: str
    text: FieldText = ""
    target_keywords: list[TargetKeyword] = Field(min_length=1, max_length=MAX_TARGETS)
    context: StoreFieldsInput | None = Field(default=None, description="The other listing fields, for facts and tone")

    @field_validator("field")
    @classmethod
    def _rewritable(cls, value: str, info: ValidationInfo) -> str:
        store = info.data.get("store")
        if store is not None and value not in REWRITE_FIELDS[store]:
            raise PydanticCustomError(
                "field_not_rewritable",
                "{store_name}: the AI can rewrite {allowed}",
                {"store_name": STORE_NAMES[store], "allowed": ", ".join(REWRITE_FIELDS[store])},
            )
        return value

    @field_validator("target_keywords")
    @classmethod
    def _dedupe_targets(cls, value: list[str], info: ValidationInfo) -> list[str]:
        return unique_targets(value, info.data.get("language", DEFAULT_LANG))

    @field_validator("context")
    @classmethod
    def _context_matches_store(cls, value: StoreFieldsInput | None, info: ValidationInfo) -> StoreFieldsInput | None:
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


class RewriteResponse(CamelModel):
    field: str
    text: str
    length: int
    limit: int
    targets: list[TargetKeywordStat] = Field(description="Target keywords in the whole listing with the new text")
    warnings: list[DensityWarning] = Field(description="Density warnings for the new text in its field")
