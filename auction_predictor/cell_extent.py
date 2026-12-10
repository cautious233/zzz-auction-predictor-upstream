"""Infer occupied cell count separately from the estimated positions of hidden cells."""
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR



ROWS, COLS = 10, 12
CAPACITY = ROWS * COLS


def cell_average_options(clues):
    stats = {}
    for clue in clues:
        if clue.get("范围") == "全仓":
            stats.setdefault(clue["指标"], set()).add(Decimal(clue["数值"]))
    means = stats.get("每格的均价", set())
    if len(means) != 1:
        return {}
    mean, = means
    if mean <= 0:
        return {}
    tolerance = Decimal(".5").scaleb(mean.as_tuple().exponent)
    counts = stats.get("总数量", set())
    minimum = int(next(iter(counts))) if len(counts) == 1 else 1
    options = {}
    # Catalog prices are multiples of 50 coins. Test the full rounding interval.
    for cells in range(max(1, minimum), 121):
        first = int(((mean-tolerance)*cells/50).to_integral_value(rounding=ROUND_CEILING))
        last = int(((mean+tolerance)*cells/50).to_integral_value(rounding=ROUND_FLOOR))
        if last >= max(1, first):
            options[cells] = range(50 * max(1, first), 50 * last + 1, 50)
    return options


def tail_prefix(occupied):
    """Complete the observed end rows of the stack, wherever the stack ends."""
    occupied = {i for i in occupied if 0 <= i < CAPACITY}
    deepest = max(occupied, default=-1) // COLS
    fixed = set()
    for row in range(max(0, deepest-1), deepest+1):
        start = row * COLS
        last = max((i for i in occupied if start <= i < start+COLS), default=start-1)
        fixed.update(range(start, last+1))
    return fixed


def feasible_counts(colors, pieces, clues, options=None, extra_occupied=0):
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

    visible = sum(colors.get(k, 0) for k in ("C", "B", "A", "S", "Z", "outline"))
    lower = max(1, visible + extra_occupied)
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
        options = cell_average_options(clues) if options is None else options
        candidates.intersection_update(options if len(averages) == 1 else ())
    return candidates, direct, averages


def aligned_count(pieces, required, colors, clues):
    counts = {Decimal(c["数值"]) for c in clues if c.get("范围")=="全仓"
              and c.get("指标") in ("总数","总数量")}
    if not pieces or counts != {len(pieces)}:
        return False
    cells = set()
    grade_areas = {}
    for y,x,yy,xx,grade in pieces:
        if grade not in ("C","B","A","S","Z") or not (0<=y<=yy<ROWS and 0<=x<=xx<COLS):
            return False
        box = {r*COLS+c for r in range(y,yy+1) for c in range(x,xx+1)}
        if box & cells:
            return False
        cells.update(box)
        grade_areas[grade] = grade_areas.get(grade,0)+len(box)
    return cells==required and all(grade_areas.get(g,0)==colors.get(g,0) for g in ("C","B","A","S","Z","outline"))


def historical_band(total, candidates, visible, model):
    bucket = "sparse" if visible<30 else "partial" if visible<65 else "dense"
    sample = (model or {}).get("extent_errors",{}).get(bucket,{})
    if sample.get("n",0)<10 or len(candidates)==1:
        return None
    low,high=total+sample["below"],total+sample["above"]
    within=[n for n in candidates if low<=n<=high]
    return (min(within),max(within),sample["n"]) if within else None


def infer_cells(colors, occupied, pieces, clues, model, known_tail=()):
    if not colors:
        return None
    seen = set(occupied)
    visible = sum(colors.get(k, 0) for k in ("C", "B", "A", "S", "Z", "outline"))
    tail = tail_prefix(seen) | set(known_tail)
    required = seen | tail
    candidates, direct, averages = feasible_counts(colors, pieces, clues, extra_occupied=len(tail-seen))
    candidates = {n for n in candidates if n >= len(required)}
    aligned = aligned_count(pieces,required,colors,clues)
    if aligned:
        candidates.intersection_update({len(required)})
    if not candidates:
        return dict(total=None, confidence="待核对", basis="盘面与占格线索冲突")
    prior = sum((model or {}).get("grade_cells", ())) or (min(candidates) + CAPACITY)/2
    # A late visible cell suggests a deeper packed board. Early boards reveal
    # little about the tail, so they carry less weight than dense boards.
    frontier = max(required, default=-1) + 1
    weight = len(seen) / max(1, frontier)
    coverage = len(seen) / max(1, prior, frontier)
    target = prior + coverage * (frontier - prior)
    if tail:
        target = max(target, frontier)
    # For a well-revealed board, the median number of further hidden cells
    # under the observed reveal rate is zero. Keep the full feasible range.
    if len(seen) > CAPACITY / 2 and weight > .5:
        target = frontier
    total = min(candidates, key=lambda n: (abs(n-target), n))
    lo, hi = min(candidates), max(candidates)
    if aligned:
        basis = "全仓件数与已见轮廓对齐"
    elif direct:
        basis = "全仓总占格线索"
    elif averages:
        basis = "全仓每格均价反推"
    else:
        basis = "已见盘面与历史占格"
    confidence = "高" if lo == hi else ("中" if hi-lo <= COLS else "低")
    band=historical_band(total,candidates,visible,model)
    if band:
        span=band[1]-band[0]
        if span<=6:confidence="高"
        elif span<=16:confidence="中"
    # Keep every detected cell in place and project only the missing cells
    # into the first open positions, proceeding left to right and top to bottom.
    missing = total - len(required)
    projected = [i for i in range(CAPACITY) if i not in required][:missing]
    footprint = required.union(projected)
    return dict(total=total, confidence=confidence, basis=basis, low=lo, high=hi, historical_band=band,
                candidate_count=len(candidates), visible=visible, footprint=sorted(footprint), projected=projected, row_implied=sorted(tail-seen))


def cell_caption(estimate):
    if estimate["total"] is None:
        return "总占格待核对 · " + estimate["basis"]
    band=estimate.get("historical_band")
    reason=f"同类盘面约 {band[0]}–{band[1]} 格" if band else estimate["basis"]
    return f"总占格 {estimate['total']} 格  ·  格数置信度 {estimate['confidence']}  ·  {reason}"
