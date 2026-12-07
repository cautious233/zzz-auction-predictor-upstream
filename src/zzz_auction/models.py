from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

QUALITY_LABELS: Dict[int, str] = {
    1: "C",
    2: "B",
    3: "A",
    4: "S",
    5: "Z",
}

LABEL_TO_QUALITY: Dict[str, int] = {v: k for k, v in QUALITY_LABELS.items()}

CATEGORY_NAMES: Dict[int, str] = {
    1: "战术装备",
    2: "工业物资",
    3: "珠宝饰品",
    4: "音像文件",
    5: "收藏纪念",
    6: "日用服饰",
}

NAME_TO_CATEGORY: Dict[str, int] = {v: k for k, v in CATEGORY_NAMES.items()}
NAME_TO_CATEGORY["服饰日用"] = NAME_TO_CATEGORY["日用服饰"]


class Collectible(BaseModel):
    item_id: int
    name: str
    value: int
    quality: int  # 1=C, 2=B, 3=A, 4=S, 5=Z
    category_id: int  # 1..6
    category_name: str
    shape_id: int
    rows: int  # shape_size[0]
    cols: int  # shape_size[1]
    occupied_cells: int


class BoardItem(BaseModel):
    """A revealed item or partial single-cell reveal on the 12x10 board."""
    r0: int
    c0: int
    r1: int  # inclusive
    c1: int  # inclusive
    has_outline: bool = True  # False for dashed single-cell partial reveals
    quality: Optional[int] = None  # 1..5 or None if grey/unknown
    category_id: Optional[int] = None  # 1..6 or None if no icon
    is_full_info: bool = False  # True if actual sprite is shown (not solid color + category icon)
    exact_item_id: Optional[int] = None

    @property
    def rows(self) -> int:
        return self.r1 - self.r0 + 1

    @property
    def cols(self) -> int:
        return self.c1 - self.c0 + 1

    @property
    def cells(self) -> int:
        return self.rows * self.cols


class StatRow(BaseModel):
    count: Optional[int] = None
    total_value: Optional[int] = None
    avg_value: Optional[float] = None
    total_cells: Optional[int] = None
    total_value_tolerance: float = 0.0
    avg_value_tolerance: float = 1.0


class RankReveal(BaseModel):
    kind: Literal["quality", "value"]
    rect: Tuple[int, int, int, int]
    text: str


class AggregateClues(BaseModel):
    rank_reveals: List[RankReveal] = Field(default_factory=list)
    by_quality: Dict[int, StatRow] = Field(default_factory=dict)
    by_category: Dict[int, StatRow] = Field(default_factory=dict)
    by_cell_size: Dict[int, StatRow] = Field(default_factory=dict)
    total_items: Optional[int] = None
    highest_quality: Optional[int] = None
    highest_quality_cells: Optional[int] = None
    largest_item_values: List[int] = Field(default_factory=list)
    exhausted_qualities: List[int] = Field(default_factory=list)
    exhausted_categories: List[int] = Field(default_factory=list)
    ref_min: Optional[int] = None
    ref_max: Optional[int] = None
    raw_texts: List[str] = Field(default_factory=list)


class MatchState(BaseModel):
    in_auction: bool = False
    screen_type: str = "idle"  # idle, board, clue_table, clue_log, debrief
    round_num: int = 0
    phase: str = ""
    board_items: List[BoardItem] = Field(default_factory=list)
    clues: AggregateClues = Field(default_factory=AggregateClues)
    last_updated: float = 0.0


class ItemEstimate(BaseModel):
    r0: int
    c0: int
    r1: int
    c1: int
    has_outline: bool
    quality: Optional[int]
    category_id: Optional[int]
    candidate_count: int
    min_value: int
    max_value: int
    mean_value: float
    sample_names: List[str] = Field(default_factory=list)


class HistogramBin(BaseModel):
    low: int
    high: int
    prob: float


class PredictionResult(BaseModel):
    min_hidden_by_size: Dict[int, int] = Field(default_factory=dict)
    visible_box_estimate: bool = False
    extra_items_iqr: Optional[tuple[int, int]] = None
    extra_items_p98: Optional[int] = None
    expected_total: float
    median_total: float
    p10: float
    p25: float
    p75: float
    p90: float
    p98: Optional[float] = None
    p98_unavailable_reason: Optional[str] = None
    known_expected: float
    known_min: int
    known_max: int
    unknown_expected: float
    estimated_total_cells: float
    revealed_cells: int
    unknown_cells: float
    recommended_bid_safe: int
    recommended_bid_fair: int
    simulations: int
    effective_sample_size: float
    item_estimates: List[ItemEstimate] = Field(default_factory=list)
    histogram: List[HistogramBin] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)
