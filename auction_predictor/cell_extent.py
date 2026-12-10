"""Infer occupied cell count separately from the estimated positions of hidden cells."""
from decimal import Decimal

from .estimate import cell_average_options

ROWS, COLS = 10, 12
CAPACITY = ROWS * COLS


def infer_cells(colors, occupied, pieces, clues, model):
    if not colors:
        return None
    whole, by_grade = {}, {}
    for clue in clues:
        metric = clue.get("指标")
        if metric not in ("总数量", "总数", "总占格数"):
            continue
        value = Decimal(clue["数值"])
        if value != int(value) or not 0 <= value <= CAPACITY:
            continue
        if clue.get("范围") == "全仓":
            stats = whole
        elif clue.get("分组") == "品质":
            stats = by_grade.setdefault(clue["对象"], {})
        else:
            continue
        stats.setdefault("总数量" if metric == "总数" else metric, set()).add(int(value))

    seen = set(occupied)
    visible = sum(colors.get(k, 0) for k in ("C", "B", "A", "S", "Z", "outline"))
    lower = max(1, visible, len(seen))
    extra_cells = sum((yy-y+1)*(xx-x+1)-1 for y,x,yy,xx,_ in pieces)
    lower = max(lower, max(whole.get("总数量", {0})) + extra_cells)
    graded_minimum = 0
    for grade in "CBASZ":
        areas = [(yy-y+1)*(xx-x+1) for y,x,yy,xx,g in pieces if g == grade]
        stats = by_grade.get(grade, {})
        graded_minimum += max(colors.get(grade, 0), max(stats.get("总占格数", {0})),
                              max(stats.get("总数量", {0})) + sum(a-1 for a in areas))
    # Unidentified outlines may belong to any of these grades.
    lower = max(lower, graded_minimum)
    candidates = set(range(lower, CAPACITY + 1))
    direct = whole.get("总占格数", set())
    for count in direct:
        candidates.intersection_update({count})
    averages = {c["数值"] for c in clues if c.get("范围") == "全仓" and c.get("指标") == "每格的均价"}
    if averages:
        candidates.intersection_update(cell_average_options(clues) if len(averages) == 1 else ())
    if not candidates:
        return dict(total=None, confidence="待核对", basis="盘面与占格线索冲突")
    prior = sum((model or {}).get("grade_cells", ())) or (lower + CAPACITY)/2
    # A late visible cell suggests a deeper packed board. Early boards reveal
    # little about the tail, so they carry less weight than dense boards.
    frontier = max(seen, default=-1) + 1
    weight = len(seen) / max(1, frontier)
    target = prior + weight * (frontier - prior)
    total = min(candidates, key=lambda n: (abs(n-target), n))
    lo, hi = min(candidates), max(candidates)
    if direct:
        basis = "全仓总占格线索"
    elif averages:
        basis = "全仓每格均价反推"
    else:
        basis = "已见盘面与历史占格"
    confidence = "高" if lo == hi else ("中" if hi-lo <= COLS else "低")
    # Keep every detected cell in place and project only the missing cells
    # into the first open positions, proceeding left to right and top to bottom.
    missing = total - len(seen)
    projected = [i for i in range(CAPACITY) if i not in seen][:missing]
    footprint = seen.union(projected)
    return dict(total=total, confidence=confidence, basis=basis, low=lo, high=hi,
                candidate_count=len(candidates), visible=visible, footprint=sorted(footprint))


def cell_caption(estimate):
    if estimate["total"] is None:
        return "总占格待核对 · " + estimate["basis"]
    return f"总占格 {estimate['total']} 格  ·  格数置信度 {estimate['confidence']}  ·  {estimate['basis']}"
