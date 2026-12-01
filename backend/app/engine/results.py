"""Result types of a keyword density analysis (plain dataclasses; the API maps them to its schemas)."""

from dataclasses import dataclass, field
from typing import Literal

from app.engine.stores import FieldStatus, Store
from app.engine.thresholds import TargetStatus

type Mode = Literal["fields", "paste"]
# "indexed": the phrase is in the app name, subtitle or keyword field. "indexed_words": not as a phrase, but
# every word is in those fields (Apple combines them). "not_indexed": only in promotional text or description.
type TargetPlacement = Literal["indexed", "indexed_words", "not_indexed"]
type Severity = Literal["high", "medium", "low"]
type WarningCode = Literal[
    "KEYWORD_STUFFING",
    "HIGH_DENSITY",
    "TARGET_MISSING",
    "TARGET_UNDERUSED",
    "FIELD_OVER_LIMIT",
    "FIELD_EMPTY",
    "FIELD_NOT_INDEXED",
]


@dataclass(frozen=True, slots=True)
class TextStats:
    total_words: int
    unique_words: int
    characters: int
    characters_no_spaces: int
    sentences: int
    stop_words_removed: int


@dataclass(frozen=True, slots=True)
class FieldStat:
    field: str
    label: str
    length: int
    limit: int
    status: FieldStatus
    indexed: bool
    words: int


@dataclass(frozen=True, slots=True)
class KeywordStat:
    phrase: str
    count: int
    density: float  # percent of all words, 2 decimals
    fields: dict[str, int]  # per-field counts, only fields where it occurs; {} in paste mode


@dataclass(frozen=True, slots=True)
class KeywordTables:
    one: list[KeywordStat]
    two: list[KeywordStat]
    three: list[KeywordStat]


@dataclass(frozen=True, slots=True)
class TargetStat:
    keyword: str
    count: int
    density: float
    fields: dict[str, int]
    status: TargetStatus
    # App Store fields mode only (not part of the API response): how the target reaches Apple's search index,
    # and the labels of the fields that hold it (or its words), for the warning text.
    placement: TargetPlacement | None = None
    placement_fields: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DensityWarning:
    code: WarningCode
    severity: Severity
    message: str
    keyword: str | None = None
    field: str | None = None


type ScoreStatus = Literal["pass", "partial", "fail", "notChecked"]
type WasteCode = Literal[
    "KEYWORD_IN_NAME",
    "KEYWORD_REPEATED",
    "PLURAL_REPEATED",
    "SPACE_AFTER_COMMA",
    "STOP_WORD_IN_KEYWORDS",
    "NAME_SUBTITLE_DUPLICATE",
]


@dataclass(frozen=True, slots=True)
class ScoreItem:
    id: str
    label: str
    points: float  # 1 decimal; 0 when not checked
    max: int
    status: ScoreStatus
    message: str


@dataclass(frozen=True, slots=True)
class ScoreFix:
    item: str  # ScoreItem.id
    priority: Severity
    points_lost: float  # 0 for a fix that only asks for missing input
    message: str


@dataclass(frozen=True, slots=True)
class AsoScore:
    """ASO Text Score 0-100 (plan section 4.3 and 21). total = earned / checked_max * 100, rounded."""

    version: str
    total: int
    earned: float
    checked_max: int
    max_points: int
    primary_keyword: str | None
    items: list[ScoreItem]
    fixes: list[ScoreFix]


@dataclass(frozen=True, slots=True)
class WasteIssue:
    code: WasteCode
    severity: Severity
    message: str
    word: str | None
    wasted_chars: int


@dataclass(frozen=True, slots=True)
class WasteCheck:
    """App Store keyword space spent on words Apple already has (plan section 21)."""

    wasted_chars: int
    keyword_field_chars: int
    issues: list[WasteIssue]


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    language: str
    store: Store | None
    mode: Mode
    stats: TextStats
    keywords: KeywordTables
    fields: list[FieldStat] = field(default_factory=list)
    targets: list[TargetStat] = field(default_factory=list)
    warnings: list[DensityWarning] = field(default_factory=list)
    score: AsoScore | None = None  # fields mode only
    waste_check: WasteCheck | None = None  # App Store fields mode only


@dataclass(frozen=True, slots=True)
class TextsAnalysisResult:
    """analyze_texts(): named texts (e.g. screenshot captions) in, keyword tables and target counts out."""

    language: str
    stats: TextStats
    keywords: KeywordTables
    targets: list[TargetStat] = field(default_factory=list)
