from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from functools import lru_cache
from typing import NamedTuple
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from .catalog import CollectibleCatalog
from .category_mean import CategoryMean
from .visible_box import visible_box_samples
from .mean_clues import MeanSampler, needs_hidden, packed_hidden_draws, slot_weights
from .models import (
    AggregateClues,
    BoardItem,
    Collectible,
    HistogramBin,
    ItemEstimate,
    MatchState,
    PredictionResult,
    QUALITY_LABELS,
    CATEGORY_NAMES,
)

BOARD_ROWS = 10
BOARD_COLS = 12
BOARD_CELLS = BOARD_ROWS * BOARD_COLS
# A row-major prefix covering 7.5 rows is a plausible completed endgame.
# A gap anywhere before the last outlined cell still rules this branch out.
MIN_ENDGAME_PREFIX = BOARD_COLS * 7 + BOARD_COLS // 2
# At P98 this corresponds to about five effective draws in the upper 2%.
MIN_P98_ESS = 250


class NoRankSamples(ValueError):
    """No complete draw supports the observed ranked reveal."""


def _placements(r, c, blocked, all_shapes):
    """Enumerate legal rectangles around a marker, including expansion up and left."""
    placements = []
    for h, w in all_shapes:
        r_start = max(0, r - h + 1)
        r_end = min(r, BOARD_ROWS - h)
        c_start = max(0, c - w + 1)
        c_end = min(c, BOARD_COLS - w)
        for rr in range(r_start, r_end + 1):
            for cc in range(c_start, c_end + 1):
                if not blocked[rr:rr+h, cc:cc+w].any():
                    placements.append((rr, cc, h, w))
    return placements


def _rect_bits(rr, cc, h, w):
    return sum(((1 << w)-1) << (r*BOARD_COLS+cc) for r in range(rr,rr+h))


def _joint_fit_checker(options):
    """Test the sampled shapes together, without enumerating all sparse-board layouts."""
    by_marker = []
    for rectangles in options.values():
        masks = defaultdict(list)
        for rr,cc,h,w in rectangles:
            masks[h,w].append(_rect_bits(rr,cc,h,w))
        by_marker.append(masks)

    @lru_cache(maxsize=2048)
    def fits(shapes):
        candidates = sorted((m.get(shape, ()) for m,shape in zip(by_marker,shapes)), key=len)
        def place(i, occupied):
            return i == len(candidates) or any(
                not occupied & mask and place(i+1, occupied | mask) for mask in candidates[i])
        return place(0, 0)
    return fits


def _dense_layouts(options, pools, solid_mask, known_count):
    """Deduplicate placements with the same item shapes so positions do not bias prices."""
    indexes = list(options)
    occupied = sum(1 << int(i) for i in np.flatnonzero(solid_mask))
    closed, legal = {}, set()
    visited = 0
    def visit(depth, mask, path):
        nonlocal visited
        visited += 1
        if visited > 4096:
            return
        if depth == len(indexes):
            shapes = tuple((h,w) for _,_,h,w in path)
            legal.add(shapes)
            if known_count or (mask.bit_count() >= MIN_ENDGAME_PREFIX and mask == (1 << mask.bit_count()) - 1):
                closed[shapes] = tuple(path)
            return
        i = indexes[depth]
        for rr,cc,h,w in options[i]:
            rect = _rect_bits(rr,cc,h,w)
            if not mask & rect and (h,w) in pools[i]:
                visit(depth+1, mask | rect, path + [(rr,cc,h,w)])
            if visited > 4096:
                break
    visit(0, occupied, [])
    if visited > 4096:
        return {}, None
    return closed, legal


def _cdf(probabilities: np.ndarray) -> list[float]:
    cumulative = np.cumsum(probabilities)
    return (cumulative / cumulative[-1]).tolist()


class FillPool(NamedTuple):
    items: List[Collectible]
    cells: np.ndarray
    probabilities: np.ndarray
    # Local to one prediction and pool: the permitted items depend only on remaining area.
    area_cdfs: dict[int, list[float]]


class AuctionPredictor:
    def __init__(self, catalog: CollectibleCatalog, seed: Optional[int] = None) -> None:
        self.catalog = catalog
        self.rng = np.random.default_rng(seed)

    def _build_pool_arrays(
        self, items: List[Collectible]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        values = np.array([it.value for it in items], dtype=np.float64)
        cells = np.array([it.occupied_cells for it in items], dtype=np.int32)
        quals = np.array([it.quality for it in items], dtype=np.int32)
        cats = np.array([it.category_id for it in items], dtype=np.int32)
        weights = np.array([self.catalog.item_weight(it) for it in items], dtype=np.float64)
        w_sum = weights.sum()
        probs = weights / w_sum if w_sum > 0 else np.ones(len(items)) / max(1, len(items))
        return values, cells, quals, cats, probs

    def _estimate_box_cell_bounds(
        self, board_items: List[BoardItem], clues: AggregateClues, *, packing_floor: int = 96
    ) -> Tuple[int, int]:
        """Estimate [min_total_cells, max_total_cells] using tight-packing rule."""
        # User rule: 12x10 grid, tightly packed top-to-bottom, left-to-right,
        # tail leaves at most ~2 rows empty => typically 96..120 cells.
        min_cells = packing_floor
        max_cells = BOARD_CELLS

        # From furthest revealed item position
        if board_items:
            max_r = max(it.r1 for it in board_items)
            max_c_at_max_r = max(it.c1 for it in board_items if it.r1 == max_r)
            # Tightly packed row-major: everything before (max_r, max_c_at_max_r) is filled
            # Be slightly conservative (-6) in case a tall item sticks down into max_r
            packed_floor = max_r * BOARD_COLS + (max_c_at_max_r + 1) - 6
            min_cells = max(min_cells, min(BOARD_CELLS, packed_floor))

            revealed_solid = sum(it.cells for it in board_items if it.has_outline)
            revealed_dashed = sum(1 for it in board_items if not it.has_outline)
            min_cells = max(min_cells, min(BOARD_CELLS, revealed_solid + revealed_dashed))

        # From sum of known quality/category total_cells clues
        q_cell_sum = sum(
            s.total_cells for s in clues.by_quality.values() if s.total_cells is not None
        )
        c_cell_sum = sum(
            s.total_cells for s in clues.by_category.values() if s.total_cells is not None
        )
        min_cells = max(min_cells, min(BOARD_CELLS, q_cell_sum), min(BOARD_CELLS, c_cell_sum))
        return min_cells, max_cells

    def _sample_to_fill_cells(
        self,
        target_cells: int,
        target_count: Optional[int],
        pool_arrays: FillPool,
    ) -> List[Collectible]:
        """Return the actual draws so all intersecting clues see the same items."""
        items, cells, probs, area_cdfs = pool_arrays
        n = len(items)
        draws = []
        if target_cells <= 0 or n == 0 or target_count == 0:
            return draws

        if target_count is not None and target_count > 0:
            rem_c = target_cells
            for k in range(target_count):
                rem_k = target_count - k
                avg_needed = rem_c / rem_k
                if rem_k == 1:
                    mask = cells == rem_c
                    if mask.any():
                        p = probs * mask
                        if p.sum() <= 0:
                            # 命中的物品权重全为 0（如大众场里只剩 Z 级 12 格），
                            # 直接归一化会 0/0 变 NaN，退化为等概率
                            p = mask.astype(np.float64)
                        p /= p.sum()
                    else:
                        dist = np.abs(cells - rem_c) + 0.5
                        p = probs / (dist ** 2)
                        if p.sum() <= 0:
                            p = 1.0 / (dist ** 2)
                        p /= p.sum()
                else:
                    feasible = cells <= max(1, rem_c - (rem_k - 1))
                    if feasible.any():
                        dist = np.abs(cells - avg_needed) + 1.0
                        p = (probs * feasible) / dist
                        if p.sum() <= 0:
                            p = feasible.astype(np.float64) / dist
                        p /= p.sum()
                    else:
                        p = probs if probs.sum() > 0 else np.full(n, 1.0 / n)
                idx = int(self.rng.choice(n, p=p))
                draws.append(items[idx])
                rem_c = max(0, rem_c - items[idx].occupied_cells)
            return draws

        rem = target_cells
        guard = 0
        while rem > 0 and guard < 80:
            guard += 1
            if rem not in area_cdfs:
                weights = probs * (cells <= rem)
                total = weights.sum()
                area_cdfs[rem] = _cdf(weights / total) if total > 0 else []
            cumulative = area_cdfs[rem]
            if not cumulative:
                break
            idx = bisect_right(cumulative, self.rng.random())
            draws.append(items[idx])
            rem -= items[idx].occupied_cells

        return draws

    def predict(self, state: MatchState, n_sim: int = 2000) -> PredictionResult:
        notes: List[str] = []
        clues = state.clues
        board_items = state.board_items
        positions = {(b.r0, b.c0, b.r1, b.c1): i for i, b in enumerate(board_items) if b.has_outline}
        ranks = sorted({(positions[r.rect], r.kind) for r in clues.rank_reveals if r.rect in positions})
        rank_indices = {i for i, _ in ranks}
        for i, kind in ranks:
            b = board_items[i]
            label = "最高价值" if kind == "value" else "最高品质"
            notes.append(f"第{b.r0+1}行第{b.c0+1}列的藏品参与全箱{label}约束。")

        # 1. Build solid occupancy mask
        solid_mask = np.zeros((BOARD_ROWS, BOARD_COLS), dtype=bool)
        for bi in board_items:
            if bi.has_outline:
                solid_mask[bi.r0 : bi.r1 + 1, bi.c0 : bi.c1 + 1] = True

        all_shapes = self.catalog.all_shapes
        blockers = solid_mask.copy()
        for b in board_items:
            blockers[b.r0, b.c0] = True
        placements = {}

        # 2. Resolve candidates for each revealed board item
        item_candidates: List[List[Collectible]] = []
        item_cdfs: List[list[float]] = []
        proposal_correction = {}
        item_estimates: List[ItemEstimate] = []

        known_min_sum = 0
        known_max_sum = 0
        known_mean_sum = 0.0

        # Determine excluded qualities (highest_quality cap, zero-count/zero-cell/zero-value clues,
        # OR already-exhausted qualities where revealed items already meet the total count/cells!)
        excluded_quals_for_grey_and_unk = set(clues.exhausted_qualities)
        excluded_cats_for_unk = set(clues.exhausted_categories)
        if clues.highest_quality is not None:
            for q in range(clues.highest_quality + 1, 6):
                excluded_quals_for_grey_and_unk.add(q)

        revealed_q_cnt: Dict[int, int] = {q: 0 for q in range(1, 6)}
        revealed_q_cells: Dict[int, int] = {q: 0 for q in range(1, 6)}
        for bi in board_items:
            if bi.quality is not None:
                revealed_q_cnt[bi.quality] += 1
                revealed_q_cells[bi.quality] += bi.cells if bi.has_outline else 1

        for q, st in clues.by_quality.items():
            if st.count == 0 or st.total_cells == 0 or st.total_value == 0:
                excluded_quals_for_grey_and_unk.add(q)
            elif st.count is not None and revealed_q_cnt[q] >= st.count:
                excluded_quals_for_grey_and_unk.add(q)
            elif st.total_cells is not None and revealed_q_cells[q] >= st.total_cells:
                excluded_quals_for_grey_and_unk.add(q)

        if excluded_quals_for_grey_and_unk:
            ex_labels = "/".join(QUALITY_LABELS[q] for q in sorted(excluded_quals_for_grey_and_unk))
            notes.append(f"已对灰色未知品质物品及未显露区域剪枝排除: {ex_labels}级")
        if excluded_cats_for_unk:
            names = "、".join(CATEGORY_NAMES[c] for c in sorted(excluded_cats_for_unk) if c in CATEGORY_NAMES)
            notes.append(f"未显露区域已排除全显品类：{names}。")

        for item_index, bi in enumerate(board_items):
            if not bi.has_outline:
                blocked = blockers.copy()
                blocked[bi.r0, bi.c0] = False
                placements[item_index] = _placements(bi.r0, bi.c0, blocked, all_shapes)
            if bi.exact_item_id is not None and bi.exact_item_id in self.catalog.by_id:
                cands = [self.catalog.by_id[bi.exact_item_id]]
            elif bi.has_outline:
                cands = self.catalog.filter_candidates(
                    quality=bi.quality,
                    category_id=bi.category_id,
                    shape=(bi.rows, bi.cols),
                )
                # Fallback if OCR/icon misread caused empty intersection
                if not cands:
                    cands = self.catalog.filter_candidates(
                        quality=bi.quality, shape=(bi.rows, bi.cols)
                    )
                if not cands:
                    cands = self.catalog.filter_candidates(shape=(bi.rows, bi.cols))
            else:
                feasible = {(h,w) for _,_,h,w in placements[item_index]}
                cands = self.catalog.filter_candidates(
                    quality=bi.quality,
                    category_id=bi.category_id,
                    allowed_shapes=feasible,
                )
                if not cands:
                    cands = self.catalog.filter_candidates(
                        quality=bi.quality, allowed_shapes=feasible
                    )
                if not cands:
                    cands = self.catalog.filter_candidates(allowed_shapes=feasible)

            if not cands:
                cands = list(self.catalog.items)

            # Prune excluded qualities on grey (unknown-quality) items
            if bi.quality is None and excluded_quals_for_grey_and_unk:
                filtered = [c for c in cands if c.quality not in excluded_quals_for_grey_and_unk]
                if filtered:
                    cands = filtered
            elif clues.highest_quality is not None:
                filtered = [c for c in cands if c.quality <= clues.highest_quality]
                if filtered:
                    cands = filtered

            vals, _, _, _, probs = self._build_pool_arrays(cands)
            item_candidates.append(cands)
            proposal = probs
            if item_index in rank_indices and bi.cells not in clues.by_cell_size:
                # Sample rare ranks often enough to test them against the unseen items.
                kind = next(kind for idx, kind in ranks if idx == item_index)
                masses = defaultdict(float)
                for it, p in zip(cands, probs):
                    if p > 0:
                        masses[getattr(it, kind)] += p
                balanced = np.array([p / masses[getattr(it, kind)] / len(masses) if p else 0
                                     for it, p in zip(cands, probs)])
                proposal = (probs + balanced) / 2
                proposal_correction[item_index] = np.divide(probs, proposal, out=np.zeros_like(probs),
                                                            where=proposal > 0)
            item_cdfs.append(_cdf(proposal))

            c_min = int(vals.min())
            c_max = int(vals.max())
            c_mean = float(np.dot(vals, probs))
            known_min_sum += c_min
            known_max_sum += c_max
            known_mean_sum += c_mean

            item_estimates.append(
                ItemEstimate(
                    r0=bi.r0,
                    c0=bi.c0,
                    r1=bi.r1,
                    c1=bi.c1,
                    has_outline=bi.has_outline,
                    quality=bi.quality,
                    category_id=bi.category_id,
                    candidate_count=len(cands),
                    min_value=c_min,
                    max_value=c_max,
                    mean_value=round(c_mean, 1),
                    sample_names=[c.name for c in sorted(cands, key=lambda x: -x.value)[:3]],
                )
            )

        # Cross-check with in-game reference min
        if clues.ref_min is not None:
            diff = clues.ref_min - known_min_sum
            if abs(diff) > 10000:
                if diff > 0:
                    notes.append(
                        f"游戏参考下限({clues.ref_min:,})高于当前解析下限({known_min_sum:,})，可能存在完整物品或高价单格未完全精确识别，已自动计入下限校准。"
                    )
                else:
                    notes.append(
                        f"解析下限({known_min_sum:,})略高于参考下限({clues.ref_min:,})，请检查盘面识别缩略图。"
                    )

        # 3. Prepare pools for constrained unknown simulation
        min_box_cells, max_box_cells = self._estimate_box_cell_bounds(board_items, clues)
        outlined = int(solid_mask.sum())
        visible_samples = None
        visible_support = n_sim
        visible_cell_samples = None
        category_mean = None
        visible_weights = None
        legal_shapes = None
        if placements and (clues.total_items == len(board_items) or
                           (state.round_num >= 4 and blockers.sum() >= MIN_ENDGAME_PREFIX)):
            shape_pools = {i: {(it.rows,it.cols) for it in item_candidates[i]} for i in placements}
            closed, legal_shapes = _dense_layouts(placements, shape_pools, solid_mask,
                                                   clues.total_items == len(board_items))
            values, areas, weights = [], [], []
            rank_weights = []
            if len(closed) <= 12:
                for path in closed.values():
                    layout = list(board_items)
                    prior = 1.0
                    for i,(rr,cc,h,w) in zip(placements,path):
                        layout[i] = layout[i].model_copy(update=dict(r0=rr,c0=cc,r1=rr+h-1,c1=cc+w-1,
                                                                    has_outline=True))
                        pool = item_candidates[i]
                        slot = slot_weights(pool, self.catalog.item_weight, observed=True)
                        prior *= sum(p for it, p in zip(pool, slot) if (it.rows, it.cols) == (h, w)) / sum(slot)
                    if not prior:
                        continue
                    result = visible_box_samples(layout, item_candidates, self.catalog, clues, self.rng,
                                                 n_sim, with_mass=True, ranks=ranks)
                    if result is not None:
                        if ranks:
                            samples, rw, evidence = result
                            rank_weights.append(rw)
                        else:
                            samples, evidence = result
                        values.append(samples)
                        areas.append(sum(b.cells for b in layout))
                        weights.append(prior * evidence)
            if values:
                mix = self.rng.choice(len(values), n_sim, p=np.array(weights)/sum(weights))
                visible_samples = np.array(values)[mix, np.arange(n_sim)]
                visible_cell_samples = np.array(areas)[mix]
                if ranks:
                    visible_weights = np.array(rank_weights)[mix, np.arange(n_sim)]
                notes.append("虚线藏品按周围空格和图鉴形状展开，已排除越界和互相重叠的布局。")
        elif (outlined and all(b.has_outline for b in board_items)
                and sum(b.cells for b in board_items) == outlined
                and (clues.total_items == len(board_items) or outlined == BOARD_CELLS
                     or (state.round_num >= 4 and outlined >= MIN_ENDGAME_PREFIX
                         and solid_mask.ravel()[:outlined].all()))):
            if not ranks and clues.total_items in (None, len(board_items)):
                category_mean = CategoryMean.for_board(board_items, item_candidates, self.catalog, clues)
            if category_mean is not None:
                values, weights = category_mean.sample([()] * n_sim, self.rng)
                if weights.any():
                    visible_samples, visible_weights = values, weights
                else:
                    category_mean = None
            if visible_samples is None:
                result = visible_box_samples(board_items, item_candidates, self.catalog,
                                             clues, self.rng, n_sim, ranks=ranks)
                if ranks and result is not None:
                    visible_samples, visible_weights, _ = result
                else:
                    visible_samples = result
            if visible_samples is None:
                notes.append("仅用可见藏品未求得满足线索的组合，采用含未知藏品的估算。")
        if visible_samples is not None:
            if visible_cell_samples is None:
                visible_cell_samples = np.full(n_sim, outlined)
            valid = visible_samples >= (clues.ref_min or 0)
            if clues.ref_max is not None:
                valid &= visible_samples <= clues.ref_max
            if visible_weights is not None:
                visible_weights[~valid] = 0
                if not visible_weights.any():
                    visible_samples = visible_weights = category_mean = None
            elif not valid.all():
                if valid.any():
                    visible_support = int(valid.sum())
                    idx = self.rng.choice(np.flatnonzero(valid), n_sim)
                    visible_samples, visible_cell_samples = visible_samples[idx], visible_cell_samples[idx]
                else:
                    visible_samples = None
        extra_possible = (visible_samples is not None and blockers.sum() < BOARD_CELLS
                          and clues.total_items != len(board_items))
        if extra_possible:
            if blockers.sum() < 96:
                min_box_cells, _ = self._estimate_box_cell_bounds(board_items, clues, packing_floor=outlined + 1)
            min_box_cells = max(min_box_cells, outlined + 1)
        max_q_allowed = clues.highest_quality or 5

        constrained_quals = {
            q
            for q, st in clues.by_quality.items()
            if st.total_cells is not None or st.count is not None
        }
        constrained_cats = {
            cid
            for cid, st in clues.by_category.items()
            if st.total_cells is not None or st.count is not None
        }

        # Pre-filter quality pools and category pools (strictly excluding pruned qualities!)
        allowed_hidden = [it for it in self.catalog.items
                          if self.catalog.item_weight(it) > 0 and it.quality not in excluded_quals_for_grey_and_unk
                          and it.category_id not in excluded_cats_for_unk]
        q_pools: Dict[int, List[Collectible]] = {
            q: [
                it
                for it in allowed_hidden if it.quality == q
            ]
            for q in range(1, 6)
        }
        c_pools: Dict[int, List[Collectible]] = {
            cid: [
                it
                for it in allowed_hidden
                if it.category_id == cid
                and it.quality not in excluded_quals_for_grey_and_unk
                and it.quality not in constrained_quals
            ]
            for cid in range(1, 7)
        }
        # Fallback if excluding constrained_quals empties a category pool
        for cid in range(1, 7):
            if not c_pools[cid]:
                c_pools[cid] = [
                    it
                    for it in allowed_hidden
                    if it.category_id == cid and it.quality not in excluded_quals_for_grey_and_unk
                ]

        free_pool = [
            it
            for it in allowed_hidden
            if it.quality not in constrained_quals
            and it.category_id not in constrained_cats
        ]
        if not free_pool:
            free_pool = allowed_hidden

        # Precompute pool arrays ONCE outside the Monte Carlo loop
        def _pack(items: List[Collectible]) -> FillPool:
            _, c, _, _, pr = self._build_pool_arrays(items)
            return FillPool(items, c, pr, {})

        q_pool_arrs = {q: _pack(lst) for q, lst in q_pools.items()}
        c_pool_arrs = {cid: _pack(lst) for cid, lst in c_pools.items()}
        free_pool_arr = _pack(free_pool)
        size_means = {sz: st.avg_value for sz, st in clues.by_cell_size.items()
                      if st.avg_value is not None and st.avg_value > 0}
        hidden_keys = {id(pool): i + len(board_items) for i, pool in enumerate(
            [free_pool_arr, *q_pool_arrs.values(), *c_pool_arrs.values()])}
        sampler = None
        packed_draw = None
        required_sizes = {}
        required_pools = {}
        if size_means:
            pools = dict(enumerate(item_candidates))
            for pool in [free_pool_arr, *q_pool_arrs.values(), *c_pool_arrs.values()]:
                pools[hidden_keys[id(pool)]] = pool.items
            for sz, mean in size_means.items():
                if needs_hidden(sz, mean, item_candidates):
                    required_sizes[sz] = 1
                    notes.append(f"{sz}格均价 {mean:,.2f} 与仅有已显露藏品不相容，暗格至少还有一件{sz}格藏品。")
            if (0 < BOARD_CELLS-outlined <= 32 and not constrained_quals
                    and not constrained_cats and clues.total_items is None
                    and (visible_samples is None or extra_possible)):
                markers = {i: (board_items[i].r0, board_items[i].c0, item_candidates[i])
                           for i in placements}
                packed_draw = packed_hidden_draws(solid_mask, free_pool, self.catalog,
                                                  min_box_cells, max_box_cells, self.rng, markers)
            if not packed_draw:
                for sz in required_sizes:
                    free_shapes = {(h,w) for h,w in all_shapes if h*w == sz and any(
                        not blockers[r:r+h,c:c+w].any()
                        for r in range(BOARD_ROWS-h+1) for c in range(BOARD_COLS-w+1))}
                    options = [it for it in allowed_hidden if (it.rows,it.cols) in free_shapes]
                    if options:
                        pool = required_pools[sz] = _pack(options)
                        key = len(board_items) + len(hidden_keys)
                        pools[key] = options
                        hidden_keys[id(pool)] = key
            sampler = MeanSampler(pools, self.catalog.item_weight, self.rng, len(board_items))

        # 4. Run Monte Carlo simulations
        sim_totals = np.zeros(n_sim, dtype=np.float64)
        sim_knowns = np.zeros(n_sim, dtype=np.float64)
        sim_unknowns = np.zeros(n_sim, dtype=np.float64)
        sim_weights = np.ones(n_sim, dtype=np.float64)
        mean_evidence = np.ones(n_sim, dtype=np.float64)
        sim_box_cells = np.zeros(n_sim, dtype=np.float64)
        sim_unk_cells = np.zeros(n_sim, dtype=np.float64)

        open_simulations = n_sim if visible_samples is None or extra_possible else 0
        if category_mean is not None and visible_samples is not None:
            notes.append(f"已按{CATEGORY_NAMES[category_mean.category]}均价和图鉴价格核对可行件数及总价。")
            if extra_possible:
                draw_tail = packed_hidden_draws(solid_mask, allowed_hidden, self.catalog,
                                                min_box_cells, max_box_cells, self.rng, {})
                if draw_tail:
                    tails = [draw_tail()[1] for _ in range(n_sim)]
                    sim_totals, sim_weights = category_mean.sample(tails, self.rng)
                    sim_weights[sim_totals < (clues.ref_min or 0)] = 0
                    if clues.ref_max is not None:
                        sim_weights[sim_totals > clues.ref_max] = 0
                if not draw_tail or not sim_weights.any():
                    extra_possible = False
                    notes.append("未取得符合均价、剩余格形及参考估值的有货样本。")
            open_simulations = 0
        check_fit = (_joint_fit_checker(placements)
                     if len(placements) > 1 and legal_shapes is None else None)
        quality_totals = any(row.total_value is not None for row in clues.by_quality.values())
        for s in range(open_simulations):
            # Sample target total occupied cells in [min_box_cells, max_box_cells]
            packed_items = None
            marker_draws = {}
            if packed_draw:
                target_box, packed_items, marker_draws = packed_draw()
            elif min_box_cells < max_box_cells:
                mode_c = min(max_box_cells, max(min_box_cells, 110))
                target_box = int(round(self.rng.triangular(min_box_cells, mode_c, max_box_cells)))
            else:
                target_box = max_box_cells
            sim_box_cells[s] = target_box

            # Sample revealed items
            k_val = 0.0
            k_cells = 0
            q_val: Dict[int, float] = {q: 0.0 for q in range(1, 6)}
            q_cnt: Dict[int, int] = {q: 0 for q in range(1, 6)}
            q_cel: Dict[int, int] = {q: 0 for q in range(1, 6)}
            c_val: Dict[int, float] = {cid: 0.0 for cid in range(1, 7)}
            c_cnt: Dict[int, int] = {cid: 0 for cid in range(1, 7)}
            c_cel: Dict[int, int] = {cid: 0 for cid in range(1, 7)}
            size_vals: Dict[int, List[float]] = {}
            members = defaultdict(list)
            drawn_shapes = []
            anchors = {}
            correction = 1.0

            for i,(cands, cumulative) in enumerate(zip(item_candidates, item_cdfs)):
                it = marker_draws.get(i)
                if it is None:
                    pick = bisect_right(cumulative, self.rng.random())
                    it = cands[pick]
                    if i in proposal_correction:
                        correction *= proposal_correction[i][pick]
                if i in rank_indices:
                    anchors[i] = it
                if (legal_shapes is not None or check_fit is not None) and i in placements:
                    drawn_shapes.append((it.rows, it.cols))
                k_val += it.value
                k_cells += it.occupied_cells
                q_val[it.quality] += it.value
                q_cnt[it.quality] += 1
                q_cel[it.quality] += it.occupied_cells
                c_val[it.category_id] += it.value
                c_cnt[it.category_id] += 1
                c_cel[it.category_id] += it.occupied_cells
                size_vals.setdefault(it.occupied_cells, []).append(float(it.value))
                if it.occupied_cells in size_means:
                    members[it.occupied_cells].append((True, it, (i, (it.rows, it.cols))))

            if required_pools and (clues.total_items is None or
                                   clues.total_items >= len(board_items)+len(required_pools)):
                target_box = min(max_box_cells, max(target_box, k_cells+sum(required_pools)))
                sim_box_cells[s] = target_box
            rem_cells = max(0, target_box - k_cells)
            sim_unk_cells[s] = rem_cells
            u_val = 0.0
            def fill(cells, count, pool, draws=None):
                nonlocal rem_cells, u_val
                for it in self._sample_to_fill_cells(cells, count, pool) if draws is None else draws:
                    rem_cells = max(0, rem_cells - it.occupied_cells)
                    u_val += it.value
                    q_val[it.quality] += it.value
                    q_cnt[it.quality] += 1
                    q_cel[it.quality] += it.occupied_cells
                    c_val[it.category_id] += it.value
                    c_cnt[it.category_id] += 1
                    c_cel[it.category_id] += it.occupied_cells
                    size_vals.setdefault(it.occupied_cells, []).append(it.value)
                    if it.occupied_cells in size_means:
                        key = hidden_keys[id(pool)], (it.rows, it.cols)
                        members[it.occupied_cells].append((False, it, key))

            for sz, pool in required_pools.items():
                if sz <= rem_cells and (clues.total_items is None or sum(q_cnt.values()) < clues.total_items):
                    fill(sz, None, pool)
            # Fill constrained qualities first
            for q in constrained_quals:
                if not q_pools[q]:
                    continue
                st = clues.by_quality[q]
                need_cells = max(0, (st.total_cells - q_cel[q])) if st.total_cells is not None else None
                need_cnt = max(0, (st.count - q_cnt[q])) if st.count is not None else None

                if need_cells is None and need_cnt is not None and need_cnt > 0:
                    # Estimate cells from count
                    avg_c = float(np.mean([it.occupied_cells for it in q_pools[q]]))
                    need_cells = min(rem_cells, max(need_cnt, int(round(need_cnt * avg_c))))
                if need_cells is not None and need_cells > 0 and need_cnt != 0:
                    fill_c = min(rem_cells, need_cells)
                    fill(fill_c, need_cnt, q_pool_arrs[q])

            # Fill constrained categories next
            for cid in constrained_cats:
                if not c_pools[cid]:
                    continue
                st = clues.by_category[cid]
                need_cells = max(0, (st.total_cells - c_cel[cid])) if st.total_cells is not None else None
                need_cnt = max(0, (st.count - c_cnt[cid])) if st.count is not None else None
                if need_cells is None and need_cnt is not None and need_cnt > 0:
                    avg_c = float(np.mean([it.occupied_cells for it in c_pools[cid]]))
                    need_cells = min(rem_cells, max(need_cnt, int(round(need_cnt * avg_c))))
                if need_cells is not None and need_cells > 0 and need_cnt != 0:
                    fill_c = min(rem_cells, need_cells)
                    fill(fill_c, need_cnt, c_pool_arrs[cid])

            # Fill remaining unconstrained cells
            rem_total_cnt: Optional[int] = None
            if clues.total_items is not None:
                used_cnt = sum(q_cnt.values())
                rem_total_cnt = max(0, clues.total_items - used_cnt)

            if rem_cells > 0:
                fill(rem_cells, rem_total_cnt, free_pool_arr, packed_items)

            if clues.total_items is not None and (sum(q_cnt.values()) != clues.total_items
                                                  or sum(q_cel.values()) != target_box):
                sim_weights[s] = 0
                continue

            for sz, mean in size_means.items():
                evidence, replacements = sampler.condition(members[sz], mean)
                mean_evidence[s] *= evidence
                for (known, old, key), new in replacements:
                    if known and key[0] in rank_indices:
                        anchors[key[0]] = new
                    if old.item_id == new.item_id:
                        continue
                    delta = new.value-old.value
                    if known:
                        k_val += delta
                    else:
                        u_val += delta
                    for sign, it in ((-1, old), (1, new)):
                        q_val[it.quality] += sign*it.value
                        q_cnt[it.quality] += sign
                        q_cel[it.quality] += sign*sz
                        c_val[it.category_id] += sign*it.value
                        c_cnt[it.category_id] += sign
                        c_cel[it.category_id] += sign*sz
                    size_vals[sz].remove(old.value)
                    size_vals[sz].append(new.value)
            # In a completed packing the hidden items have already been valued;
            # the in-game lower bound applies to their combined box total below.
            if clues.ref_min is not None and not packed_draw and not extra_possible:
                k_val = max(k_val, float(clues.ref_min))
            total_v = k_val + u_val
            log_w = 0.0

            # Exact substitution for known total_value clues!
            for q, st in clues.by_quality.items():
                if st.total_value is not None:
                    total_v = total_v - q_val[q] + st.total_value
            for cid, st in clues.by_category.items():
                if st.total_value is not None:
                    if quality_totals:
                        # Category and quality totals may cover the same item.
                        error = c_val[cid] - st.total_value
                        log_w -= 0.5 * (error / max(1000, st.total_value * 0.05)) ** 2
                    else:
                        total_v = total_v - c_val[cid] + st.total_value

            # Importance weighting for average-value clues
            for key in constrained_quals:
                row = clues.by_quality[key]
                if ((row.count is not None and row.count != q_cnt[key]) or
                        (row.total_cells is not None and row.total_cells != q_cel[key])):
                    log_w -= 12.0
            for key in constrained_cats:
                row = clues.by_category[key]
                if ((row.count is not None and row.count != c_cnt[key]) or
                        (row.total_cells is not None and row.total_cells != c_cel[key])):
                    log_w -= 12.0
            if clues.largest_item_values and size_vals:
                largest_values = size_vals[max(size_vals)]
                if any(value not in largest_values for value in clues.largest_item_values):
                    log_w -= 12.0
            for q, st in clues.by_quality.items():
                if st.avg_value is not None and q_cnt[q] > 0:
                    sim_avg = q_val[q] / q_cnt[q]
                    sigma = max(5000.0, 0.25 * st.avg_value)
                    log_w -= 0.5 * ((sim_avg - st.avg_value) / sigma) ** 2
            for cid, st in clues.by_category.items():
                if st.avg_value is not None and c_cnt[cid] > 0:
                    sim_avg = c_val[cid] / c_cnt[cid]
                    sigma = max(5000.0, 0.25 * st.avg_value)
                    log_w -= 0.5 * ((sim_avg - st.avg_value) / sigma) ** 2
            sim_totals[s] = max(float(clues.ref_min or 0), total_v)
            sim_knowns[s] = k_val
            sim_unknowns[s] = max(0.0, sim_totals[s] - k_val)
            sim_weights[s] = math.exp(max(-30.0, log_w)) * correction
            for i, kind in ranks:
                if kind == "quality":
                    top = max(q for q, count in q_cnt.items() if count)
                    matches = anchors[i].quality == top
                    ties = q_cnt[top]
                else:
                    top = max(max(values) for values in size_vals.values())
                    matches = anchors[i].value == top
                    ties = sum(values.count(top) for values in size_vals.values())
                sim_weights[s] *= (1 / ties if matches else 0)
            if extra_possible and (u_val == 0 or total_v < (clues.ref_min or 0)
                                   or (clues.ref_max is not None and total_v > clues.ref_max)):
                sim_weights[s] = 0
            if ((legal_shapes is not None and tuple(drawn_shapes) not in legal_shapes)
                    or (check_fit is not None and not check_fit(tuple(drawn_shapes)))):
                sim_weights[s] = 0

        constraints_matched = True
        if size_means and open_simulations:
            conditioned = sim_weights * mean_evidence
            if conditioned.any():
                sim_weights = conditioned
            else:
                constraints_matched = False
                notes.append("本次采样未找到同时满足占格均价和布局的组合；该分布未通过均价约束。")
                if visible_samples is not None:
                    extra_possible = False
        extra_iqr = None
        extra_p98 = None
        if visible_samples is not None:
            if extra_possible and sim_weights.any():
                order = np.argsort(sim_totals)
                weights = np.cumsum(sim_weights[order])
                extra_p25, extra_p75, extra_p98 = (
                    int(sim_totals[order[np.searchsorted(weights, q * weights[-1])]])
                    for q in (0.25, 0.75, 0.98)
                )
                extra_iqr = (extra_p25, extra_p75)
                extra_ess = weights[-1]**2 / np.dot(sim_weights, sim_weights)
                if extra_ess < MIN_P98_ESS:
                    extra_p98 = None
                    notes.append("尾部有货情形的有效样本不足，暂不发布该情形的 P98。")
                notes.append("主报价按可见藏品填满当前盘面估算；另列尾部仍有藏品的区间。")
            sim_totals = visible_samples
            sim_knowns = sim_totals
            sim_unknowns.fill(0)
            sim_box_cells[:] = visible_cell_samples
            sim_unk_cells.fill(0)
            if visible_weights is None:
                sim_weights.fill(1)
            else:
                sim_weights = visible_weights
        # Normalize importance weights
        w_sum = sim_weights.sum()
        if w_sum <= 0:
            if clues.total_items is not None:
                raise NoRankSamples("没有满足总件数和占格约束的模拟样本")
            if ranks:
                raise NoRankSamples("本批模拟未命中已定位的最高品质或最高价值线索")
            constraints_matched = False
            sim_weights = np.ones(n_sim) / n_sim
        else:
            sim_weights /= w_sum
        ess = float(1.0 / np.sum(sim_weights ** 2))
        if visible_samples is not None:
            ess = min(ess, visible_support)

        # Weighted quantiles
        order = np.argsort(sim_totals)
        sorted_v = sim_totals[order]
        sorted_w = sim_weights[order]
        cdf = np.cumsum(sorted_w)

        def wq(q_prob: float) -> float:
            idx = int(np.searchsorted(cdf, q_prob))
            idx = min(max(0, idx), n_sim - 1)
            return float(sorted_v[idx])

        expected_total = float(np.dot(sim_totals, sim_weights))
        known_expected = float(np.dot(sim_knowns, sim_weights))
        unknown_expected = float(np.dot(sim_unknowns, sim_weights))
        p10, p25, p50, p75, p90 = wq(0.10), wq(0.25), wq(0.50), wq(0.75), wq(0.90)

        # Build 16-bin histogram between p02 and p98
        h_low, h_high = wq(0.02), wq(0.98)
        p98_reason = None
        if ess < MIN_P98_ESS:
            p98_reason = "有效样本不足"
        elif not constraints_matched and visible_samples is None:
            p98_reason = "约束未满足"
        p98 = None if p98_reason else round(h_high, 0)
        if h_high <= h_low:
            h_high = h_low + 100000.0
        edges = np.linspace(h_low, h_high, 17)
        hist_counts, _ = np.histogram(sim_totals, bins=edges, weights=sim_weights)
        histogram = [
            HistogramBin(low=int(edges[i]), high=int(edges[i + 1]), prob=round(float(hist_counts[i]), 4))
            for i in range(len(hist_counts))
        ]

        # Recommended bids (rounded to 50,000 steps like in-game)
        def round_50k(x: float) -> int:
            return max(0, int(round(x / 50000.0) * 50000))

        revealed_cells = sum(bi.cells for bi in board_items if bi.has_outline) + sum(
            1 for bi in board_items if not bi.has_outline
        )

        return PredictionResult(
            min_hidden_by_size=required_sizes,
            visible_box_estimate=visible_samples is not None,
            extra_items_iqr=extra_iqr,
            extra_items_p98=extra_p98,
            expected_total=round(expected_total, 0),
            median_total=round(p50, 0),
            p10=round(p10, 0),
            p25=round(p25, 0),
            p75=round(p75, 0),
            p90=round(p90, 0),
            p98=p98,
            p98_unavailable_reason=p98_reason,
            known_expected=round(known_expected, 0),
            known_min=known_min_sum,
            known_max=known_max_sum,
            unknown_expected=round(unknown_expected, 0),
            estimated_total_cells=round(float(np.dot(sim_box_cells, sim_weights)), 1),
            revealed_cells=revealed_cells,
            unknown_cells=round(float(np.dot(sim_unk_cells, sim_weights)), 1),
            recommended_bid_safe=round_50k(p25 * 0.92),
            recommended_bid_fair=round_50k(p50 * 0.88),
            simulations=n_sim,
            effective_sample_size=round(ess, 1),
            item_estimates=item_estimates,
            histogram=histogram if p98_reason is None else [],
            notes=notes,
        )
