import json
import math
import re
from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .cell_extent import cell_average_options, feasible_counts


def canonical_category(name):
    # The detail card and recorded clue use opposite word order for this category.
    return "日用服饰" if name == "服饰日用" else name


def clue_fields(text):
    text = re.sub(r"(?<=\d)，(?=\d{3}(?:\D|$))",",",text.replace("品品质","品质"))
    group = re.search(
        r"([CBASZ])级|([\u4e00-\u9fff]{2,8})类|(?:恰好为|占格数为|占格为|为)(\d+)格的藏品",
        text,
    )
    dimension = key = None
    if group:
        if group[1]:
            dimension, key = "品质", group[1]
        elif group[2]:
            dimension, key = (
                "品类",
                re.sub(r"^(?:显示|已揭示|所有|已知)+", "", group[2]),
            )
        else:
            dimension, key = "占格", group[3]
    if key is None:
        category = re.search(r"(工业物资|服饰日用|日用服饰|战术装备|珠宝饰品|音像文件|收藏纪念)(?=藏品)", text)
        if category:
            dimension, key = "品类", category[1]
    named = re.search(r"(工业物资|服饰日用|日用服饰|战术装备|珠宝饰品|音像文件|收藏纪念)(?:品类|类)",text)
    if named and dimension=="品类":
        key=canonical_category(named[1])
    pattern = r"(每格的均价|平均单件价值|平均价值|平均占格数|总价值|总数量|总占格数|占格数|总数)(?:为|是|[:=])?(\d+(?:,\d{3})*(?:\.\d+)?)(?![\d,.])"
    stat = re.search(pattern, text)
    info = {"文本": text}
    if text.startswith("已揭示"):
        info["类型"] = "已揭示信息"
    if key:
        info.update({"分组": dimension, "对象": key})
    if stat:
        info.update({"指标": stat[1], "数值": str(Decimal(stat[2].replace(",", "")))})
        if re.fullmatch(r"(?:所有|全部|本场|全场|本局|盲盒内(?:所有)?)藏品(?:的|,其|，其|占格)?", text[:stat.start()]):
            info["范围"] = "全仓"
    draw = re.search(r"随机(?:显示|揭示)?(\d+)件", text)
    if draw:
        info["揭示件数"] = int(draw[1])
        selector = re.search("最高品质|最高价值|占格最多|占格最少", text)
        if selector:
            info["筛选"] = selector[0]
        unit_price = re.fullmatch(r"随机(?:显示|揭示)?1件(?:最高品质|最高价值|占格最多)?藏品的价值(?:为|是)(\d+(?:,\d{3})*)[。]?",text)
        if unit_price:
            info["单件实价"] = int(unit_price[1].replace(",", ""))
    attrs = [
        a
        for a in ("轮廓", "占格数", "品质", "品类", "价值")
        if a in text.split("藏品")[-1]
    ]
    if attrs:
        info["属性"] = attrs
    return info


def minimum_count(mean, capacity, first=1, *, catalog_prices=False):
    tolerance = Decimal(".5").scaleb(mean.as_tuple().exponent)
    # Size-group catalog sums use 50-coin increments, as in cell_average_options.
    # Older/custom price sets may admit only a whole-coin solution.
    for step in ((50, 1) if catalog_prices else (1,)):
        for count in range(first, capacity + 1):
            total = mean * count
            nearest = (total / step).to_integral_value() * step
            if abs(total - nearest) <= tolerance * count:
                return count
    return None


def price_floor(clues, category_minima=None):
    # Disjoint categories can be added within one partition. Across partitions
    # the same collectible may appear several times, so take the largest bound.
    grouped = {}
    for clue in clues:
        if not all(k in clue for k in ("指标", "数值", "分组", "对象")):
            continue
        stats = grouped.setdefault((clue["分组"], clue["对象"]), {})
        stats[clue["指标"]] = Decimal(clue["数值"])
    totals = {}
    for (axis, group), s in grouped.items():
        mean = s.get("平均单件价值", s.get("平均价值", Decimal(0)))
        capacity = 120 // max(1, int(group)) if axis == "占格" else 120
        tolerance = Decimal(".5").scaleb(mean.as_tuple().exponent)
        known = (category_minima or {}).get(group, 0) if axis == "品类" else 0
        first = max(1, math.ceil(known/(mean+tolerance))) if mean > 0 else 1
        count = s.get("总数量", s.get("总数", minimum_count(mean, capacity, first, catalog_prices=axis=="占格") or 1))
        value = max(known, s.get("总价值", 0), int(max(0, mean - tolerance) * count))
        totals[axis] = totals.get(axis, 0) + value
    for group, value in (category_minima or {}).items():
        if ("品类", group) not in grouped:
            totals["品类"] = totals.get("品类", 0) + value
    return int(max(totals.values(), default=0))


def anchor_fits(anchor, area, occupied):
    y,x,_ = anchor
    for h in range(1, min(area,10)+1):
        w,remainder=divmod(area,h)
        if remainder or w>12:
            continue
        for top in range(max(0,y-h+1),min(y,10-h)+1):
            for left in range(max(0,x-w+1),min(x,12-w)+1):
                if all((r,c)==(y,x) or (r,c) not in occupied
                       for r in range(top,top+h) for c in range(left,left+w)):
                    return True
    return False


def count_evidence(clues, pieces, anchors=()):
    """Find feasible counts whose integer total rounds to the displayed mean."""
    sizes = {}
    for y, x, yy, xx, _ in pieces:
        area = (yy - y + 1) * (xx - x + 1)
        sizes[area] = sizes.get(area, 0) + 1
    evidence = {}
    occupied = {(r,c) for y,x,yy,xx,_ in pieces for r in range(y,yy+1) for c in range(x,xx+1)}
    occupied.update((y,x) for y,x,_ in anchors)
    for clue in clues:
        if clue.get("分组") != "占格" or not clue.get("指标", "").startswith("平均"):
            continue
        area = int(clue["对象"])
        if area < 1 or area > 120:
            continue
        avg = Decimal(clue["数值"])
        count = minimum_count(avg, 120 // area, max(1, sizes.get(area, 0)), catalog_prices=True)
        if count is not None:
            possible = sum(anchor_fits(a,area,occupied) for a in anchors)
            evidence[str(area)] = {
                "至少有": count,
                "识别到的矩形": sizes.get(area, 0),
                "可展开的定位": possible,
                "暗区至少另有": max(0,count-sizes.get(area,0)-possible),
            }
    return evidence


def shape_features(pieces):
    premium = [
        (yy - y + 1) * (xx - x + 1)
        for y, x, yy, xx, grade in pieces
        if grade in ("A", "S", "Z")
    ]
    return [
        sum(area == 1 for area in premium) / 8,
        sum(area for area in premium if area >= 4) / 20,
    ]


def features(bounds, colors):
    lo, hi = bounds
    return [
        math.log1p(lo / 1e6),
        math.log1p(hi / 1e6),
        (colors.get("A", 0) + colors.get("S", 0) + colors.get("Z", 0)) / 30,
        colors.get("empty", 0) / 60,
        colors.get("outline", 0) / 12,
    ]


def spread_features(bounds, colors, pieces=()):
    lo, hi = bounds
    return [
        math.log(max(hi - lo, 1) / 1e6),
        math.log1p(lo / 1e6),
        colors.get("outline", 0) / 12,
        colors.get("empty", 0) / 60,
        (colors.get("S", 0) + colors.get("Z", 0)) / 10,
    ] + shape_features(pieces)


@dataclass(frozen=True)
class Forecast:
    bid: int
    mean: int
    low: int
    high: int
    upper: int
    bins: list
    tail: dict | None = None
    bin_edges: list | None = None
    basis: str = ""
    posterior: dict | None = None
    deductions: list | None = None


def whole_box_range(clues):
    stats = {}
    for clue in clues:
        if clue.get("范围") == "全仓":
            stats.setdefault(clue["指标"], set()).add(Decimal(clue["数值"]))
    unique = {k: next(iter(v)) for k,v in stats.items() if len(v) == 1}
    total = unique.get("总价值")
    if total and total == int(total):
        return int(total), int(total)
    for metric, count in (("平均单件价值","总数量"), ("平均价值","总数量"), ("每格的均价","总占格数")):
        avg, n = unique.get(metric), unique.get(count)
        if avg is not None and n and 1 <= n <= 120 and int(n) == n:
            error = Decimal("0.5").scaleb(avg.as_tuple().exponent)
            low = int(((avg-error)*n).to_integral_value(rounding=ROUND_CEILING))
            high = math.ceil((avg+error)*n)-1
            if 0 < low <= high:
                return low, high
    return None


def sampled_forecast(prices, basis):
    low,bid,high,upper = np.rint(np.quantile(prices,[.25,.30,.75,.98])).astype(int).tolist()
    if prices[0] == prices[-1]:
        return Forecast(bid,bid,low,high,upper,[len(prices)],bin_edges=[bid,bid],basis=basis)
    bins,edges = np.histogram(prices,16)
    return Forecast(bid,round(float(np.mean(prices))),low,high,upper,bins.tolist(),bin_edges=edges.tolist(),basis=basis)


def totals_from_cell_average(clues):
    return sorted({value for prices in cell_average_options(clues).values() for value in prices})


def composition(colors, clues, model, pieces=()):
    grades = "CBASZ"
    revealed = set()
    count_limits = {}
    grade_counts = {}
    whole_count = None
    ceiling = 4
    maxima = set()
    for clue in clues:
        text = clue["文本"]
        revealed.update(re.findall(r"显示所有([CBASZ])级", text))
        maximum = re.search(r"(?:本场藏品的)?最高品质为([CBASZ])", text)
        if maximum:
            ceiling = min(ceiling, grades.index(maximum[1]))
            maxima.add(maximum[1])
        if clue.get("分组") == "品质" and clue.get("指标") == "总占格数":
            count_limits[clue["对象"]] = int(Decimal(clue["数值"]))
        if clue.get("指标") in ("总数量","总数"):
            n = Decimal(clue["数值"])
            if n == int(n) and 0 <= n <= 120:
                if clue.get("分组") == "品质":
                    grade_counts[clue["对象"]] = int(n)
                elif clue.get("范围") == "全仓":
                    whole_count = int(n)
    obs = np.array([colors.get(k, 0) for k in grades], dtype=float)
    if len(maxima)==1:
        highest=next(iter(maxima))
        if count_limits.get(highest,1)>0 and grade_counts.get(highest,1)>0 and not any(colors.get(g,0) for g in grades[ceiling+1:]):
            obs[ceiling]=max(1,obs[ceiling])
    for grade,n in grade_counts.items():
        # Each unseen piece needs at least one cell; colors can include anchors.
        areas = [(yy-y+1)*(xx-x+1) for y,x,yy,xx,g in pieces if g == grade]
        if len(areas) <= n:
            idx = grades.index(grade)
            minimum = sum(areas) + n-len(areas)
            if minimum <= 120-(obs.sum()-obs[idx]):
                obs[idx] = max(obs[idx], minimum)
            if len(areas)==n and sum(areas)==obs[idx]:
                revealed.add(grade)
    for k, limit in count_limits.items():
        if 0 <= limit <= 120:
            obs[grades.index(k)] = limit
            revealed.add(k)
    eligible = np.array(
        [k not in revealed and i <= ceiling for i, k in enumerate(grades)]
    )
    profiles = model.get("composition_profiles")
    if profiles:
        profiles = np.asarray(profiles,dtype=float)
        # Only boards containing the declared highest grade are comparable.
        if len(maxima)==1 and not colors.get(grades[ceiling],0):
            compatible=profiles[(profiles[:,ceiling]>0)&(profiles[:,ceiling+1:].sum(axis=1)==0)]
            if len(compatible):profiles=compatible
        typical = profiles.mean(axis=0)
        # Average the still-possible cells across boards. Observing more than
        # the mean of a grade does not rule out another item of that grade.
        remaining = np.maximum(profiles - obs,0).mean(axis=0)
        remaining += typical / max(1,typical.sum())
    else:
        typical = np.asarray(model["grade_cells"])
        remaining = np.maximum(0,typical-obs)
    mix = remaining * eligible
    if mix.sum() == 0:
        mix = eligible.astype(float)
    if mix.sum():
        mix /= mix.sum()
    unit = np.array(model["cell_prices"])
    trusted = float(obs @ unit)
    added = max(0, obs.sum() - sum(colors.get(k, 0) for k in grades))
    open_cells = max(0, colors.get("outline", 0) - added)
    if whole_count and len(pieces) <= whole_count:
        # Existing rectangles use their full area. Other pieces use at least one
        # cell each. Some of those cells already appear in the color counts.
        min_area = whole_count + sum((yy-y+1)*(xx-x+1)-1 for y,x,yy,xx,_ in pieces)
        if min_area <= 120:
            open_cells = max(open_cells, min_area-obs.sum())
    # Explicit gray outlines always occupy space. Remaining dark cells may or may not.
    empty_case = trusted + float(mix @ unit) * open_cells
    room = max(0, 120 - int(obs.sum()) - open_cells)
    implied = max(0, typical.sum() - obs.sum() - open_cells)
    loaded_case = empty_case + float(mix @ unit) * min(room, max(1, implied))
    return max(1, empty_case), max(1, loaded_case)


def conditioned_location(colors, pieces, clues, model, scenarios, *, reconcile_categories=False, capped=()):
    grades = dict(zip("CBASZ", model["cell_prices"]))
    unit = float(np.average(model["cell_prices"], weights=model["grade_cells"]))
    known = sum(colors.get(g, 0) for g in grades)
    # The prior is a log median. Cell rates, averages and subtotals are arithmetic
    # expectations. Blend them on that scale before constructing the distribution.
    log_mean_shift = model["scatter"]**2 / 2
    prior = math.exp(model["prior_log"] + log_mean_shift) * 1e6
    location = prior + (sum(scenarios) / 2 - prior) * min(1, known / 120)
    groups = {}
    for clue in clues:
        if all(k in clue for k in ("分组", "对象", "指标", "数值")):
            groups.setdefault((clue["分组"], clue["对象"]), {})[clue["指标"]] = Decimal(clue["数值"])
    # Each dimension partitions the same box. Combine alternatives without adding
    # a size correction to a quality correction for the same items.
    changes = {}
    mean_area = sum((yy-y+1)*(xx-x+1) for y,x,yy,xx,_ in pieces) / len(pieces) if pieces else 1
    for (axis, key), stats in groups.items():
        if axis == "品类" and key in capped:
            continue
        avg = stats.get("平均单件价值", stats.get("平均价值"))
        total = stats.get("总价值")
        if avg is None and total is None:
            continue
        area = int(key) if axis == "占格" else 1
        if not 1 <= area <= 120:
            continue
        visible = []
        for y, x, end_y, end_x, grade in pieces:
            size = (end_y - y + 1) * (end_x - x + 1)
            if (axis == "占格" and size == area) or (axis == "品质" and grade == key):
                visible.append(size * grades.get(grade, unit))
        exact = stats.get("总数量", stats.get("总数"))
        if axis == "品类" and total is not None and exact is None and (reconcile_categories or avg is not None):
            # A category subtotal by itself supplies a floor. Its item count
            # cannot be assumed to be one when replacing a portion of the prior.
            if avg is None or avg <= 0:
                continue
            tolerance = Decimal(".5").scaleb(avg.as_tuple().exponent)
            possible = [n for n in range(1, 121) if abs(total-avg*n) <= tolerance*n]
            if len(possible) != 1:
                continue
            exact = possible[0]
        at_least = minimum_count(avg, 120 // area, max(1, len(visible)), catalog_prices=axis=="占格") if avg is not None else None
        count = int(exact) if exact is not None else max(len(visible), at_least or 1)
        if count < len(visible) or count * area > 120:
            continue
        measured = float(total if total is not None else avg * count)
        baseline_area = mean_area if axis == "品类" and (reconcile_categories or exact is not None) else area
        expected = sum(visible) + (count - len(visible)) * baseline_area * grades.get(key, unit)
        changes[axis] = changes.get(axis, 0) + measured - expected
    if changes:
        location += sum(changes.values()) / len(changes)
    return math.log(max(location, prior * .1) / 1e6) - log_mean_shift


def closed_inventory(colors,pieces,clues,rates,item_prices,board_categories):
    counts={Decimal(c["数值"]) for c in clues if c.get("范围")=="全仓" and c.get("指标") in ("总数量","总数")}
    if counts!={len(pieces)} or not pieces:
        return None
    cells=set()
    boxes={}
    for p in map(tuple,pieces):
        y,x,yy,xx,g=p
        if g not in rates or not (0<=y<=yy<10 and 0<=x<=xx<12): return None
        area={(r,c) for r in range(y,yy+1) for c in range(x,xx+1)}
        if cells & area: return None
        cells.update(area)
        boxes[p]=len(area)
    if len(cells)!=120-colors.get("empty",0): return None
    if any(sum(a for p,a in boxes.items() if p[4]==g)!=colors.get(g,0) for g in rates):return None
    constraints=[]
    for c in clues:
        metric=c.get("指标")
        if metric not in ("总价值","平均价值","平均单件价值"): continue
        axis,key=c.get("分组"),c.get("对象")
        if axis=="品质": group={p for p in boxes if p[4]==key}
        elif axis=="占格": group={p for p,a in boxes.items() if str(a)==key}
        elif axis=="品类" and all(p in board_categories for p in boxes):
            group={p for p in boxes if canonical_category(board_categories[p])==canonical_category(key)}
        else: continue
        if group:
            n=1 if metric=="总价值" else len(group)
            total=Decimal(c["数值"])*n
            # Published item prices are whole coins. Only lock a unique sum.
            err=Decimal(0) if n==1 or metric=="总价值" else Decimal(".5").scaleb(Decimal(c["数值"]).as_tuple().exponent)*n
            lo,hi=math.ceil(total-err),math.floor(total+err)
            if lo!=hi and metric!="总价值":
                lo,hi=50*math.ceil((total-err)/50),50*math.floor((total+err)/50)
            if lo==hi: constraints.append((group,lo))
    exact={p:v[0] for p,v in item_prices.items() if p in boxes and len(set(v))==1}
    fixed=sum(exact.values())
    covered=set(exact)
    for group,total in sorted(constraints,key=lambda entry:-len(entry[0])):
        remaining=group-exact.keys()
        subtotal=total-sum(exact[p] for p in group & exact.keys())
        if subtotal<0 or (not remaining and subtotal!=0): return None
        if remaining and not remaining & covered:
            covered.update(remaining)
            fixed+=subtotal
    residual=sum(sum(item_prices[p])/len(item_prices[p]) if p in item_prices else a*rates[p[4]]
                 for p,a in boxes.items() if p not in covered)
    return fixed,residual,len(covered)


def legacy_predict(bounds, colors, clues, model, final=True, pieces=(), item_prices=None, extra_occupied=0, item_categories=None, board_categories=None, unlocated=(), fixed_subtotal=0):
    clues = [dict(c, 对象=canonical_category(c["对象"])) if c.get("分组") == "品类" and "对象" in c
             else c for c in clues]
    samples = 3000 if final else 1024
    locked = whole_box_range(clues)
    if locked:
        return sampled_forecast(np.linspace(*locked,samples), "全仓线索")
    item_prices = item_prices or {}
    item_categories = {p:canonical_category(c) for p,c in (item_categories or {}).items()}
    minimum_by_category = {}
    for box, values in item_prices.items():
        category = item_categories.get(box)
        if category:
            minimum_by_category[category] = minimum_by_category.get(category, 0) + min(values)
    for detail in unlocated:
        category = canonical_category(detail.get("category"))
        if category:
            minimum_by_category[category] = minimum_by_category.get(category,0) + detail["minimum"]
    item_floor = sum(min(v) for v in item_prices.values()) + sum(d["minimum"] for d in unlocated)
    group_floor = price_floor(clues, minimum_by_category)
    options = cell_average_options(clues)
    if options:
        counts, _, _ = feasible_counts(colors or {}, pieces, clues, options, extra_occupied)
        floor = max(group_floor, max((c.get("单件实价", 0) for c in clues), default=0),
                    item_floor)
        prices, weights = [], []
        prior = (model or {}).get("occupied_cell_prior")
        for count in sorted(counts):
            valid = [p for p in options[count] if p >= floor]
            if not valid:
                continue
            mass = 1.0
            if prior:
                # Student predictive density for a new board under the historical sample.
                n, center, sd = prior
                mass = (1 + ((count-center)/sd)**2 / ((n-1)*(1+1/n))) ** (-n/2)
            prices.extend(valid)
            weights.extend([mass/len(valid)] * len(valid))
        if prices:
            cumulative = np.cumsum(weights)
            draws = cumulative[-1] * (np.arange(samples) + .5) / samples
            values = np.asarray(prices)[np.searchsorted(cumulative, draws)]
            return sampled_forecast(np.sort(values), "全仓格均价候选" if len(set(prices)) == 1 else "格均价与占格分布")

    if not bounds or not colors or not model:
        return None
    single_floor = max((c.get("单件实价",0) for c in clues),default=0)
    floor = max(bounds[0], group_floor, single_floor, item_floor)
    ceiling = max(bounds[1], model["prior_upper"], floor + 1)
    location = model["prior_log"]
    tail = None
    if "cell_prices" in model:
        occupied_colors = dict(colors, outline=colors.get("outline", 0) + extra_occupied)
        bare, loaded = composition(occupied_colors, clues, model, pieces)
        measured_categories = {c["对象"] for c in clues if c.get("分组") == "品类"
                               and c.get("指标") in ("总价值", "平均单件价值", "平均价值")}
        # Even a partly identified subset cannot be worth more than the known
        # subtotal for its entire category. Remove only the excess already in
        # the board estimate, without assigning a value to individual pieces.
        totals = {}
        for clue in clues:
            if clue.get("分组")=="品类" and clue.get("指标")=="总价值":
                totals.setdefault(clue["对象"],set()).add(Decimal(clue["数值"]))
        rates = dict(zip("CBASZ",model["cell_prices"]))
        matched = {}
        for y,x,yy,xx,grade in pieces:
            name = canonical_category((board_categories or {}).get((y,x,yy,xx,grade)))
            if name in totals and grade in rates:
                matched[name] = matched.get(name,0) + (yy-y+1)*(xx-x+1)*rates[grade]
        capped = {k:v-float(next(iter(totals[k]))) for k,v in matched.items()
                  if len(totals[k])==1 and v>next(iter(totals[k]))}
        excess = sum(capped.values())
        bare,loaded = max(1,bare-excess),max(1,loaded-excess)
        # Switch to joint category accounting only with a confirmed link between
        # a priced board item and an aggregate. Unlinked groups keep their prior.
        location = conditioned_location(colors, pieces, clues, model, (bare, loaded),
                                        reconcile_categories=bool(measured_categories.intersection(minimum_by_category)), capped=capped)
        if item_prices or unlocated:
            generic = float(np.average(model["cell_prices"],weights=model["grade_cells"]))
            fixed_groups={(c.get("分组"),c.get("对象")) for c in clues
                          if c.get("文本")=="均价反推" and c.get("指标")=="总价值"}
            delta = sum(sum(values)/len(values) - (yy-y+1)*(xx-x+1)*rates.get(grade,generic)
                        for (y,x,yy,xx,grade),values in item_prices.items()
                        if item_categories.get((y,x,yy,xx,grade)) not in measured_categories
                        and ("品质",grade) not in fixed_groups
                        and ("占格",str((yy-y+1)*(xx-x+1))) not in fixed_groups)
            valued_groups = {(c.get("分组"),c.get("对象")) for c in clues
                             if c.get("指标") in ("总价值","平均单件价值","平均价值")}
            for detail in unlocated:
                h,w = detail["size"]
                grade = detail["grade"]
                if (canonical_category(detail.get("category")) not in measured_categories and
                        ("品质",grade) not in valued_groups and ("占格",str(h*w)) not in valued_groups):
                    delta += max(0, detail["minimum"] - h*w*rates.get(grade,generic))
            if delta:
                shift = model["scatter"]**2 / 2
                expected = math.exp(location+shift)*1e6 + delta
                # The truncation below already enforces the floor.
                location = math.log(max(floor * .1,expected)/1e6) - shift
                bare, loaded = max(1,bare+delta), max(1,loaded+delta)
    if final and "cell_prices" in model:
        tail = {}
        for name, value in (("尾部为空", bare), ("尾部有货", loaded)):
            scenario = NormalDist(math.log(value / 1e6) - model["scatter"]**2/2, model["scatter"])
            lower = scenario.cdf(math.log(floor / 1e6))
            upper = scenario.cdf(math.log(ceiling / 1e6))
            if upper - lower > 1e-9 and (name == "尾部为空" or loaded > bare):
                tail[name] = [
                    round(1e6 * math.exp(scenario.inv_cdf(lower + (upper - lower) * p)))
                    for p in (0.25, 0.75)
                ]
    fixed=0
    basis=model.get("basis","")
    closed=closed_inventory(colors,pieces,clues,dict(zip("CBASZ",model["cell_prices"])),item_prices,board_categories or {}) if "cell_prices" in model else None
    if closed:
        fixed,residual,n=closed
        if residual==0:
            return sampled_forecast(np.full(samples,fixed),"全仓逐件与分组实价")
        basis += f" · 全仓{len(pieces)}件对齐，{n}件有金额约束"
        # The game's estimate is a noisy second observation of the unpriced
        # remainder. A wide interval or one below proven prices has little weight.
        rlo,rhi=bounds[0]-fixed,bounds[1]-fixed
        location=math.log(max(1,residual)/1e6)-model["scatter"]**2/2
        if 0<rlo<rhi:
            variance=model["scatter"]**2
            w=variance/(2*variance+(.5*math.log(rhi/rlo))**2)
            location+=w*(.5*(math.log(rlo/1e6)+math.log(rhi/1e6))-location)
        floor=max(1,floor-fixed)
        ceiling=max(floor+1,ceiling-fixed)
        tail=None
    if fixed_subtotal and not closed:
        # The board/group estimate already includes this subtotal. Apply the price
        # dispersion to the unpriced remainder, then add the guaranteed cash back.
        fixed=fixed_subtotal
        shift=model["scatter"]**2/2
        remaining=max(1,1e6*math.exp(location+shift)-fixed)
        location=math.log(remaining/1e6)-shift
        floor=max(1,floor-fixed)
        ceiling=max(floor+1,ceiling-fixed)
        tail=None
    distribution = NormalDist(location, model["scatter"])
    # Condition the predicted log-price on the range still possible in this game.
    a = distribution.cdf(math.log(max(floor, 1) / 1e6))
    b = distribution.cdf(math.log(max(ceiling, 1) / 1e6))
    if b - a < 1e-9:
        if ceiling != floor:
            return None
        return Forecast(floor, floor, floor, floor, floor, [samples], bin_edges=[floor, floor])

    def quantile(p):
        return fixed + round(1e6 * math.exp(distribution.inv_cdf(a + p * (b - a))))

    prices = [quantile((i + 0.5) / samples) for i in range(samples)]
    # Keep identical bin boundaries when the final round refines the same curve.
    chart_range = (quantile(.5/3000), quantile(1-.5/3000))
    hist, edges = np.histogram(prices, bins=16, range=chart_range)
    bid = quantile(0.3)
    return Forecast(
        bid,
        round(sum(prices) / len(prices)),
        quantile(0.25),
        quantile(0.75),
        quantile(0.98),
        hist.tolist(),
        tail,
        edges.tolist(),
        basis,
    )


def peak_band(quote):
    bins, edges = quote["bins"], quote["bin_edges"]
    i = int(np.argmax(bins))
    lo, hi = round(edges[i]), round(edges[i+1])
    return lo, hi, (quote.get("posterior") or {}).get("peak_value",round((lo+hi)/2)), bins[i]/max(1,sum(bins))


def predict(bounds, colors, clues, model, final=True, pieces=(), item_prices=None,
            extra_occupied=0, item_categories=None, board_categories=None, unlocated=(), occupied_cells=(),
            inverse_domains=None):
    from .inverse_prices import WHOLE, describe, infer_averages
    from .joint_inventory import profile_for
    categories={p:canonical_category(c) for p,c in {**(board_categories or {}),**(item_categories or {})}.items()}
    prices=item_prices or {}
    domains=inverse_domains if inverse_domains is not None else infer_averages(clues,colors,pieces,extra_occupied,prices,categories)
    deductions=describe(domains,prices,pieces,categories)
    if any(not rows for rows in domains.values()):
        # Older or custom catalogues can have prices in whole coins. An explicit
        # count and a rounding interval containing one integer can still prove it.
        direct=whole_box_range(clues)
        if list(domains)==[WHOLE] and direct and direct[0]==direct[1] and direct[0]%50:
            unit=infer_averages(clues,colors,pieces,extra_occupied,prices,categories,price_step=1)
            if {r[2] for r in unit.get(WHOLE,())}=={direct[0]}:
                return replace(sampled_forecast(np.full(3000 if final else 1024,direct[0]),"全仓线索"),
                               deductions=describe(unit,prices,pieces,categories))
        return None
    clues=list(clues)
    subtotals={}
    ambiguous=False
    for (axis,key),rows in domains.items():
        for col,metric in enumerate(("总数量","总占格数","总价值")):
            values={r[col] for r in rows}
            if len(values)!=1 or None in values:continue
            v=values.pop()
            scope={"范围":"全仓"} if axis=="全仓" else {"分组":axis,"对象":key}
            clues.append(dict(scope,文本="均价反推",指标=metric,数值=str(v)))
            if axis!="全仓" and metric=="总价值":
                subtotals[axis]=subtotals.get(axis,0)+v
        if axis!="全仓" and len(rows)>1:ambiguous=True
    fixed=max(subtotals.values(),default=0)
    cfg=(model or {}).get("inventory")
    n=3000 if final else 1024
    if WHOLE in domains:
        rows=domains[WHOLE]
        floor=max(fixed,price_floor(clues),sum(min(v) for v in prices.values()),
                  max((c.get("单件实价",0) for c in clues),default=0))
        rows=[r for r in rows if r[2]>=floor]
        if not rows:return None
        domains=dict(domains)
        domains[WHOLE]=tuple(rows)
        deductions=describe(domains,prices,pieces,categories)
        totals=np.array([r[2] for r in rows])
        if totals.min()==totals.max():
            return replace(sampled_forecast(np.full(n,totals[0]),"全仓均价反推"),deductions=deductions)
        if len(domains)==1:
            weights=np.ones(len(rows))
            prior=(model or {}).get("occupied_cell_prior")
            if cfg:
                sizes=np.sum(cfg["profiles"],axis=1)
                prior=len(sizes),sizes.mean(),max(1.,sizes.std())
            if prior and prior[0]>1 and prior[2]>0 and all(r[1] is not None for r in rows):
                k,mu,sd=prior
                weights=(1+((np.array([r[1] for r in rows])-mu)/sd)**2/((k-1)*(1+1/k)))**(-k/2)
            cumulative=weights.cumsum()
            draws=totals[np.searchsorted(cumulative,cumulative[-1]*(np.arange(n)+.5)/n)]
            return replace(sampled_forecast(np.sort(draws),"全仓均价候选"),deductions=deductions)
        ambiguous=True
    # Multiple remaining group totals must share an inventory. Use the venue
    # simulator for these cases even when the normal quote uses the fast model.
    if ambiguous and not cfg and model and colors and bounds:
        cfg=profile_for(model.get("venue"),"联合库存（实验）")
    if ambiguous and not cfg:return None
    q=_predict_remaining(bounds,colors,clues,model,final,pieces,prices,extra_occupied,
                         item_categories,board_categories,unlocated,occupied_cells,cfg,fixed,domains)
    return replace(q,deductions=deductions) if deductions and q else q


def _predict_remaining(bounds,colors,clues,model,final,pieces,item_prices,extra_occupied,
                       item_categories,board_categories,unlocated,occupied_cells,cfg,fixed,domains):
    args=(bounds,colors,clues,model,final,pieces,item_prices,extra_occupied,item_categories,board_categories,unlocated)
    if not cfg:
        from .reveal_info import CATEGORIES, GRADES, coverage
        covered=coverage(tuple(c["文本"] for c in clues)).get("轮廓",set())
        full=[clue_fields(f"显示所有{g}级藏品") for g in GRADES if all((k,g) in covered for k in CATEGORIES)]
        return legacy_predict(bounds,colors,[*clues,*full],*args[3:],fixed_subtotal=fixed)
    if not domains and whole_box_range(clues):
        return legacy_predict(*args)
    if not colors or not bounds:
        return None
    from .joint_inventory import simulate
    from dataclasses import replace
    groups={p:canonical_category(c) for p,c in {**(board_categories or {}),**(item_categories or {})}.items()}
    clues=[dict(c,对象=canonical_category(c["对象"])) if c.get("分组")=="品类" else c for c in clues]
    quote,reason=simulate(bounds,colors,clues,pieces,item_prices or {},groups,unlocated,
                          extra_occupied,cfg,final,occupied_cells,domains)
    if quote is not None:
        return quote
    # A continuous reference fallback could produce totals between legal candidates.
    if any(len(rows)>1 for rows in domains.values()):
        return None
    if fixed:
        residual=legacy_predict(*args,fixed_subtotal=fixed)
        if residual:
            return replace(residual,basis="均价小计锁定 · 余项回退",posterior={"fallback":reason})
    # Keep a broad independently calibrated price reference when the board cannot
    # be reconciled. Never attach an invented inventory or its probabilities.
    center,a,b=cfg["reference"]
    loc=center+a*math.log(max(1,bounds[0])/1e6)+b*math.log(max(1,bounds[1])/1e6)
    distribution=NormalDist(loc,max(.35,cfg["reference_sd"]))
    n=3000 if final else 1024
    floor=max(bounds[0],price_floor(clues),sum(min(v) for v in (item_prices or {}).values()),
              max((c.get("单件实价",0) for c in clues),default=0))
    start=distribution.cdf(math.log(max(1,floor)/1e6))
    if start>=1-1e-10:
        return None
    values=np.array([1e6*math.exp(distribution.inv_cdf(start+(1-start)*(i+.5)/n)) for i in range(n)])
    from .hidden_scenarios import price_bins
    bins,edges,peak=price_bins(np.rint(values))
    return replace(sampled_forecast(values,"参考区间回退 · "+reason),bins=bins,bin_edges=edges,posterior={"fallback":reason,"peak_value":peak})


def load_model():
    return json.loads(
        Path(__file__).with_name("calibration.json").read_text(encoding="utf8")
    )


def venue_estimator(venue, confirmed_values=()):
    model = load_model()
    model["venue"]=venue
    if venue == "新贵场":
        return model
    # Shrink the venue's typical log value toward the board model. Few matches
    # shift the level gradually and cannot collapse the distribution to one bin.
    values = [math.log(v / 1e6) for v in confirmed_values if v > 0]
    n = len(values)
    shift = (float(np.median(values))-model["prior_log"]) * n/(n+1) if n else 0
    scale = math.exp(shift)
    model["prior_log"] += shift
    # Venue totals include the effect of revealing more high-grade cells. Only
    # the residual price difference at a comparable grade mix applies per cell.
    premium = model.get("grade_price_scale_by_venue", {}).get(venue, scale)
    model["composition_profiles"] = model.get("grade_profiles_by_venue", {}).get(venue)
    model["cell_prices"] = [rate*premium for rate in model["cell_prices"]]
    model["prior_upper"] = round(model["prior_upper"]*scale)
    model["basis"] = f"{venue or '场次待确认'}·盘面估价" + (f"（参考{n}局）" if n else "")
    return model
