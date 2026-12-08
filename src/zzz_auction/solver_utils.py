"""从上游 dev-leek 分支的 solver.py 摘出的零依赖工具函数。

上游用 OR-Tools CP-SAT 建模，但下面这些是纯数学/位运算，不依赖任何求解器，
可以直接接到本项目的 FillPool 蒙特卡洛引擎上：

- ``rect_to_mask`` / ``can_tile_board``：12x10 位棋盘与精确铺满判定（2D 排布剪枝）
- ``infer_ulp`` / ``avg_bounds`` / ``snap_avg_total``：还原游戏显示精度
  （``325.83K`` 这类缩写既可能四舍五入也可能截断，这里给出容差区间）
- ``build_equiv_classes``：把「同品质+同品类+同尺寸+同价值」的藏品合并成等价类
- ``_shape_upper_bounds`` / ``_fast_choice``：尺寸上界与 CDF 快速抽样

来源：Secrtect/zzz-auction-predictor @ dev-leek（solver.py）
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .catalog import CollectibleCatalog
from .models import Collectible


BOARD_ROWS = 10
BOARD_COLS = 12
BOARD_CELLS = BOARD_ROWS * BOARD_COLS

QUALITY_VALUE_GCD: Dict[int, int] = {1: 50, 2: 50, 3: 500, 4: 1000, 5: 50000}

SHAPES_LIST: List[Tuple[int, int]] = [
    (1, 1),
    (1, 2),
    (2, 1),
    (2, 2),
    (2, 3),
    (3, 2),
    (3, 3),
    (3, 4),
    (4, 3),
]
SHAPE_TO_IDX: Dict[Tuple[int, int], int] = {s: i for i, s in enumerate(SHAPES_LIST)}
SHAPE_AREAS: Tuple[int, ...] = tuple(h * w for h, w in SHAPES_LIST)

_PLACE_MASKS: List[List[Optional[int]]] = []
_PLACE_MAX_IDX: List[List[int]] = []
for _h, _w in SHAPES_LIST:
    masks_for_s: List[Optional[int]] = []
    max_for_s: List[int] = []
    for _idx in range(BOARD_CELLS):
        _r, _c = divmod(_idx, BOARD_COLS)
        if _r + _h > BOARD_ROWS or _c + _w > BOARD_COLS:
            masks_for_s.append(None)
            max_for_s.append(BOARD_CELLS)
        else:
            _m = 0
            for _dr in range(_h):
                for _dc in range(_w):
                    _m |= 1 << ((_r + _dr) * BOARD_COLS + (_c + _dc))
            masks_for_s.append(_m)
            max_for_s.append((_r + _h - 1) * BOARD_COLS + (_c + _w - 1))
    _PLACE_MASKS.append(masks_for_s)
    _PLACE_MAX_IDX.append(max_for_s)


def rect_to_mask(r0: int, c0: int, r1: int, c1: int) -> int:
    m = 0
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            m |= 1 << (r * BOARD_COLS + c)
    return m


def can_tile_board(
    fixed_occ: int,
    shape_counts: Sequence[int],
    total_cells: int,
    budget: int = 3500,
) -> bool:
    """Exact 120-bit bitboard tiling check for row-major prefix [0, total_cells)."""
    prefix_mask = (1 << total_cells) - 1
    if fixed_occ & ~prefix_mask:
        return False
    rem_cells = total_cells - fixed_occ.bit_count()
    if sum(c * a for c, a in zip(shape_counts, SHAPE_AREAS)) != rem_cells:
        return False

    cnt = list(shape_counts)
    dead: set[Tuple[int, Tuple[int, ...]]] = set()
    rem_budget = budget

    def dfs(occ: int) -> bool:
        nonlocal rem_budget
        inv = (~occ) & prefix_mask
        if inv == 0:
            return all(c == 0 for c in cnt)
        if rem_budget <= 0:
            return True
        rem_budget -= 1
        lsb = inv & -inv
        i = lsb.bit_length() - 1
        frontier = (occ >> i) & 0xFFFFFFFFFFFF
        key = (frontier, tuple(cnt))
        if key in dead:
            return False

        for s_idx, c_rem in enumerate(cnt):
            if c_rem <= 0:
                continue
            m = _PLACE_MASKS[s_idx][i]
            if m is None or (m & occ) != 0:
                continue
            if _PLACE_MAX_IDX[s_idx][i] >= total_cells:
                continue
            cnt[s_idx] -= 1
            if dfs(occ | m):
                return True
            cnt[s_idx] += 1

        dead.add(key)
        return False

    return dfs(fixed_occ)


@dataclass(frozen=True)
class EquivClass:
    idx: int
    quality: int
    category_id: int
    rows: int
    cols: int
    area: int
    shape_idx: int
    value: int
    prior_weight: float
    members: Tuple[Collectible, ...]


def infer_ulp(val: float, is_avg: bool = False) -> int:
    iv = int(round(val))
    if iv == 0:
        return 0
    if iv >= 1_000_000 and iv % 10_000 == 0:
        return 10_000
    if iv >= 1_000:
        return 10
    return 1 if is_avg else 0


def avg_bounds(avg_val: float, ulp: Optional[float] = None) -> Tuple[Fraction, Fraction]:
    """Use the actual display tick; retain the legacy fallback for old saved states."""
    if avg_val == 0:
        return Fraction(0), Fraction(0)
    tick = Fraction(str(ulp if ulp is not None else infer_ulp(avg_val, is_avg=True)))
    value = Fraction(str(avg_val))
    return max(Fraction(0), value - tick), value + tick


def snap_avg_total(avg_val: float, count: int, gcd_step: int, ulp: Optional[float] = None) -> Optional[int]:
    if count <= 0:
        return 0 if avg_val == 0 else None
    lower, upper = avg_bounds(avg_val, ulp)
    lo, hi = math.ceil(count * lower), math.floor(count * upper)
    m_lo = ((lo + gcd_step - 1) // gcd_step) * gcd_step
    if m_lo > hi:
        return None
    m_best = round(count * Fraction(str(avg_val)) / gcd_step) * gcd_step
    return int(m_best if lo <= m_best <= hi else m_lo)


def build_equiv_classes(catalog: CollectibleCatalog) -> List[EquivClass]:
    groups: Dict[Tuple[int, int, int, int, int], List[Collectible]] = {}
    for it in catalog.items:
        key = (it.quality, it.category_id, it.rows, it.cols, it.value)
        groups.setdefault(key, []).append(it)

    classes: List[EquivClass] = []
    for idx, (key, mems) in enumerate(sorted(groups.items())):
        q, cid, r, c, val = key
        w_sum = sum(catalog.item_weight(m) for m in mems)
        classes.append(
            EquivClass(
                idx=idx,
                quality=q,
                category_id=cid,
                rows=r,
                cols=c,
                area=r * c,
                shape_idx=SHAPE_TO_IDX[(r, c)],
                value=val,
                prior_weight=max(1e-9, w_sum),
                members=tuple(mems),
            )
        )
    return classes


def _shape_upper_bounds(solid_mask: int, u_cells: int) -> List[int]:
    bounds: List[int] = []
    prefix_mask = (1 << u_cells) - 1
    for s_idx, (h, w) in enumerate(SHAPES_LIST):
        area = h * w
        if area == 1:
            bounds.append(u_cells)
            continue
        union_mask = 0
        for i in range(u_cells):
            m = _PLACE_MASKS[s_idx][i]
            if m is not None and (m & solid_mask) == 0 and _PLACE_MAX_IDX[s_idx][i] < u_cells:
                union_mask |= m
        union_mask &= prefix_mask
        bounds.append(union_mask.bit_count() // area)
    return bounds


def _fast_choice(rng: np.random.Generator, cdf: np.ndarray) -> int:
    u = float(rng.random()) * float(cdf[-1])
    idx = int(np.searchsorted(cdf, u, side="right"))
    return min(idx, len(cdf) - 1)
