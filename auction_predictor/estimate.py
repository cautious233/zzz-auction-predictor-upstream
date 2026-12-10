import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from statistics import NormalDist

import numpy as np


def clue_fields(text):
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
    pattern = r"(每格的均价|平均单件价值|平均价值|总价值|总数量|总占格数|占格数|总数)(?:为|是|[:=])?(\d+(?:,\d{3})*(?:\.\d+)?)(?![\d,.])"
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


def minimum_count(mean, capacity):
    tolerance = Decimal(".5").scaleb(mean.as_tuple().exponent)
    for count in range(1, capacity + 1):
        total = mean * count
        if abs(total - total.to_integral_value()) <= tolerance * count:
            return count
    return None


def price_floor(clues):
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
        count = s.get("总数量", s.get("总数", minimum_count(mean, capacity) or 1))
        tolerance = Decimal(".5").scaleb(mean.as_tuple().exponent)
        value = max(s.get("总价值", 0), int(max(0, mean - tolerance) * count))
        totals[axis] = totals.get(axis, 0) + value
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
        count = minimum_count(avg, 120 // area)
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
            high = int(((avg+error)*n).to_integral_value(rounding=ROUND_FLOOR))
            if 0 < low <= high:
                return low, high
    return None


def sampled_forecast(prices, basis):
    low,bid,high,upper = np.rint(np.quantile(prices,[.25,.30,.75,.98])).astype(int).tolist()
    if prices[0] == prices[-1]:
        return Forecast(bid,bid,low,high,upper,[len(prices)],bin_edges=[bid,bid],basis=basis)
    bins,edges = np.histogram(prices,16)
    return Forecast(bid,round(float(np.mean(prices))),low,high,upper,bins.tolist(),bin_edges=edges.tolist(),basis=basis)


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


def totals_from_cell_average(clues):
    return sorted({value for prices in cell_average_options(clues).values() for value in prices})


def composition(colors, clues, model, pieces=()):
    grades = "CBASZ"
    revealed = set()
    count_limits = {}
    grade_counts = {}
    whole_count = None
    ceiling = 4
    for clue in clues:
        text = clue["文本"]
        revealed.update(re.findall(r"显示所有([CBASZ])级", text))
        maximum = re.search(r"(?:本场藏品的)?最高品质为([CBASZ])", text)
        if maximum:
            ceiling = min(ceiling, grades.index(maximum[1]))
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
    for grade,n in grade_counts.items():
        # Each unseen piece needs at least one cell; colors can include anchors.
        areas = [(yy-y+1)*(xx-x+1) for y,x,yy,xx,g in pieces if g == grade]
        if len(areas) <= n:
            idx = grades.index(grade)
            minimum = sum(areas) + n-len(areas)
            if minimum <= 120-(obs.sum()-obs[idx]):
                obs[idx] = max(obs[idx], minimum)
            if n == 0 and obs[idx] == 0:
                revealed.add(grade)
    for k, limit in count_limits.items():
        if 0 <= limit <= 120:
            obs[grades.index(k)] = limit
            revealed.add(k)
    eligible = np.array(
        [k not in revealed and i <= ceiling for i, k in enumerate(grades)]
    )
    mix = np.maximum(0, np.array(model["grade_cells"]) - obs) * eligible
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
    implied = max(0, sum(model["grade_cells"]) - obs.sum() - open_cells)
    loaded_case = empty_case + float(mix @ unit) * min(room, max(1, implied))
    return max(1, empty_case), max(1, loaded_case)


def conditioned_location(colors, pieces, clues, model, scenarios):
    grades = dict(zip("CBASZ", model["cell_prices"]))
    unit = float(np.average(model["cell_prices"], weights=model["grade_cells"]))
    known = sum(colors.get(g, 0) for g in grades)
    prior = math.exp(model["prior_log"]) * 1e6
    location = prior + (sum(scenarios) / 2 - prior) * min(1, known / 120)
    groups = {}
    for clue in clues:
        if all(k in clue for k in ("分组", "对象", "指标", "数值")):
            groups.setdefault((clue["分组"], clue["对象"]), {})[clue["指标"]] = Decimal(clue["数值"])
    # Each dimension partitions the same box. Combine alternatives without adding
    # a size correction to a quality correction for the same items.
    changes = {}
    for (axis, key), stats in groups.items():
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
        at_least = minimum_count(avg, 120 // area) if avg is not None else None
        count = int(exact) if exact is not None else max(len(visible), at_least or 1)
        if count < len(visible) or count * area > 120:
            continue
        measured = float(total if total is not None else avg * count)
        expected = sum(visible) + (count - len(visible)) * area * grades.get(key, unit)
        changes[axis] = changes.get(axis, 0) + measured - expected
    if changes:
        location += sum(changes.values()) / len(changes)
    return math.log(max(location, prior * .1) / 1e6)


def predict(bounds, colors, clues, model, final=True, pieces=(), item_prices=None):
    clues = list(clues)
    samples = 3000 if final else 1024
    locked = whole_box_range(clues)
    if locked:
        return sampled_forecast(np.linspace(*locked,samples), "全仓线索")
    possible = totals_from_cell_average(clues)
    if possible:
        return sampled_forecast(np.asarray(possible), "全仓格均价候选")
    if not bounds or not colors or not model:
        return None
    item_prices = item_prices or {}
    single_floor = max((c.get("单件实价",0) for c in clues),default=0)
    item_floor = sum(min(values) for values in item_prices.values())
    floor = max(bounds[0], price_floor(clues), single_floor, item_floor)
    ceiling = max(bounds[1], model["prior_upper"], floor + 1)
    location = model["prior_log"]
    tail = None
    if "cell_prices" in model:
        bare, loaded = composition(colors, clues, model, pieces)
        location = conditioned_location(colors, pieces, clues, model, (bare, loaded))
        if item_prices:
            rates = dict(zip("CBASZ",model["cell_prices"]))
            generic = float(np.average(model["cell_prices"],weights=model["grade_cells"]))
            delta = sum(sum(values)/len(values) - (yy-y+1)*(xx-x+1)*rates.get(grade,generic)
                        for (y,x,yy,xx,grade),values in item_prices.items())
            location = math.log(max(floor, math.exp(location)*1e6 + delta)/1e6)
            bare, loaded = max(1,bare+delta), max(1,loaded+delta)
    if final and "cell_prices" in model:
        tail = {}
        for name, value in (("尾部为空", bare), ("尾部有货", loaded)):
            scenario = NormalDist(math.log(value / 1e6), model["scatter"])
            lower = scenario.cdf(math.log(floor / 1e6))
            upper = scenario.cdf(math.log(ceiling / 1e6))
            if upper - lower > 1e-9 and (name == "尾部为空" or loaded > bare):
                tail[name] = [
                    round(1e6 * math.exp(scenario.inv_cdf(lower + (upper - lower) * p)))
                    for p in (0.25, 0.75)
                ]
    distribution = NormalDist(location, model["scatter"])
    # Condition the predicted log-price on the range still possible in this game.
    a = distribution.cdf(math.log(max(floor, 1) / 1e6))
    b = distribution.cdf(math.log(max(ceiling, 1) / 1e6))
    if b - a < 1e-9:
        if ceiling != floor:
            return None
        return Forecast(floor, floor, floor, floor, floor, [samples], bin_edges=[floor, floor])

    def quantile(p):
        return round(1e6 * math.exp(distribution.inv_cdf(a + p * (b - a))))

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
        model.get("basis", ""),
    )


def load_model():
    return json.loads(
        Path(__file__).with_name("calibration.json").read_text(encoding="utf8")
    )


def venue_estimator(venue, confirmed_values=()):
    model = load_model()
    if venue == "新贵场":
        return model
    # Shrink the venue's typical log value toward the board model. Few matches
    # shift the level gradually and cannot collapse the distribution to one bin.
    values = [math.log(v / 1e6) for v in confirmed_values if v > 0]
    n = len(values)
    shift = (float(np.median(values))-model["prior_log"]) * n/(n+1) if n else 0
    scale = math.exp(shift)
    model["prior_log"] += shift
    model["cell_prices"] = [rate*scale for rate in model["cell_prices"]]
    model["prior_upper"] = round(model["prior_upper"]*scale)
    model["basis"] = f"{venue or '场次待确认'}·盘面估价" + (f"（参考{n}局）" if n else "")
    return model
