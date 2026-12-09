import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal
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
    pattern = r"(平均单件价值|平均价值|总价值|总数量|总占格数|占格数|总数)(?:为|是|[:=])(\d+(?:,\d{3})*(?:\.\d+)?)(?![\d,.])"
    stat = re.search(pattern, text)
    info = {"文本": text}
    if text.startswith("已揭示"):
        info["类型"] = "已揭示信息"
    if key:
        info.update({"分组": dimension, "对象": key})
    if stat:
        info.update({"指标": stat[1], "数值": str(Decimal(stat[2].replace(",", "")))})
    draw = re.search(r"随机(?:显示|揭示)?(\d+)件", text)
    if draw:
        info["揭示件数"] = int(draw[1])
        selector = re.search("最高品质|最高价值|占格最多|占格最少", text)
        if selector:
            info["筛选"] = selector[0]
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


def count_evidence(clues, pieces):
    """Find feasible counts whose integer total rounds to the displayed mean."""
    sizes = {}
    for y, x, yy, xx, _ in pieces:
        area = (yy - y + 1) * (xx - x + 1)
        sizes[area] = sizes.get(area, 0) + 1
    evidence = {}
    for clue in clues:
        if clue.get("分组") != "占格" or not clue.get("指标", "").startswith("平均"):
            continue
        area = int(clue["对象"])
        if area < 1 or area > 120:
            continue
        avg = Decimal(clue["数值"])
        count = minimum_count(avg, 120 // area)
        if count is not None:
            evidence[str(area)] = {
                "至少有": count,
                "识别到的矩形": sizes.get(area, 0),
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


def composition(colors, clues, model):
    grades = "CBASZ"
    revealed = set()
    count_limits = {}
    ceiling = 4
    for clue in clues:
        text = clue["文本"]
        revealed.update(re.findall(r"显示所有([CBASZ])级", text))
        maximum = re.search(r"(?:本场藏品的)?最高品质为([CBASZ])", text)
        if maximum:
            ceiling = min(ceiling, grades.index(maximum[1]))
        if clue.get("分组") == "品质" and clue.get("指标") == "总占格数":
            count_limits[clue["对象"]] = int(Decimal(clue["数值"]))
    obs = np.array([colors.get(k, 0) for k in grades], dtype=float)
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
    # Explicit gray outlines always occupy space. Remaining dark cells may or may not.
    empty_case = trusted + float(mix @ unit) * open_cells
    room = max(0, 120 - int(obs.sum()) - open_cells)
    implied = max(0, sum(model["grade_cells"]) - obs.sum() - open_cells)
    loaded_case = empty_case + float(mix @ unit) * min(room, max(1, implied))
    return max(1, empty_case), max(1, loaded_case)


def predict(bounds, colors, clues, model, final=True, pieces=()):
    if not bounds or not colors or not model:
        return None
    floor = max(bounds[0], price_floor(clues))
    if "fractions" in model:
        if not final:
            return None
        prices = (
            np.quantile(model["fractions"], (np.arange(1024) + 0.5) / 1024)
            * (bounds[1] - bounds[0])
            + bounds[0]
        )
        prices = np.maximum(max(1, price_floor(clues)), prices)
        low, bid, high, upper = (
            np.rint(np.quantile(prices, [0.25, 0.30, 0.75, 0.98])).astype(int).tolist()
        )
        bins, edges = np.histogram(prices, 16)
        return Forecast(bid, round(float(prices.mean())), low, high, upper, bins.tolist(), bin_edges=edges.tolist())
    ceiling = bounds[1] if final else max(bounds[1], model["prior_upper"], floor + 1)
    if floor > ceiling:
        return None
    x = features(bounds, colors)
    location = (
        float(np.dot(x, model["weights"]) + model["offset"])
        if final
        else model["prior_log"]
    )
    tail = None
    if final and "cell_prices" in model:
        bare, loaded = composition(colors, clues, model)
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
        return Forecast(floor, floor, floor, floor, floor, [1], bin_edges=[floor, floor])

    def quantile(p):
        return round(1e6 * math.exp(distribution.inv_cdf(a + p * (b - a))))

    prices = [quantile((i + 0.5) / 1024) for i in range(1024)]
    hist, edges = np.histogram(prices, bins=16, range=(floor, ceiling))
    bid = quantile(0.3)
    if final and "risk_weights" in model:
        # A second estimate measures how far actual boxes exceed the displayed floor.
        # Take its downside quantile when an absolute-price fit would bid higher.
        z = float(
            np.dot(spread_features(bounds, colors, pieces), model["risk_weights"])
            + model["risk_lower"]
        )
        guard = bounds[0] + (ceiling - bounds[0]) / (
            1 + math.exp(-max(-45, min(45, z)))
        )
        bid = max(floor, min(bid, round(guard)))
        # Require two independent games to support a premium shape count. A single
        # unusual box is weak evidence for spending above the game's lower estimate.
        excess = np.maximum(
            0, np.asarray(shape_features(pieces)) - model["shape_limit"]
        )
        support = math.exp(-float(np.sum(excess / model["shape_scale"])))
        bid = round(floor + (bid - floor) * support)
    return Forecast(
        bid,
        round(sum(prices) / len(prices)),
        quantile(0.25),
        quantile(0.75),
        quantile(0.98),
        hist.tolist(),
        tail,
        edges.tolist(),
    )


def load_model():
    return json.loads(
        Path(__file__).with_name("calibration.json").read_text(encoding="utf8")
    )
