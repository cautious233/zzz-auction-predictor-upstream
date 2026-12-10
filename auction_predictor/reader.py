"""Read the 16:9 game client. Coordinates are fractions of the client, not the desktop."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


def crop(image, x, y, right, bottom):
    h, w = image.shape[:2]
    return image[round(y * h) : round(bottom * h), round(x * w) : round(right * w)]


def normalize(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).replace(
        "品品质", "品质"
    )


def number(text):
    text = normalize(text).strip().replace(".", ",")
    if re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d+)", text):
        return int(text.replace(",", ""))


def reference(line):
    parts = re.split(r"[~～〜→至一—-]", normalize(line))
    if len(parts) == 2:
        lo, hi = (number(s) for s in parts)
        if lo is not None and hi is not None and 0 < lo <= hi:
            return lo, hi


def checked_clue(rows):
    text = ""
    for row in rows:
        if row.startswith(("●", "我的出价", "可出价次数", "本轮已购")):
            break
        if re.fullmatch(r"[\d,.]+。?", row) and not re.search(r"(?:为|是|[:=])[\d,.]*$", text):
            break
        text += row
        if "。" in row:
            break
    text = text.split("。", 1)[0].strip()
    return "" if re.search(r"[?？]", text) else text


def recorded_clues(rows):
    # The closing drawer briefly shows the shop or bid controls underneath.
    if any(re.search(r"本轮已购|购买线索|待购", row) for row in rows):
        return []
    clues = []
    current = ""
    for row in rows:
        if re.search(r"我的出价|可出价次数", row):
            break
        tagged = "线索:" in row
        row = row.split("线索:", 1)[-1]
        if tagged or not current or current.endswith("。"):
            if current:
                clues.append(current.rstrip("。"))
            current = row if re.search("显示|揭示|藏品|总价值|平均", row) else ""
        elif re.match(r"(?:随机|显示|揭示|所有|已揭示)", row):
            clues.append(current)
            current = row
        else:
            current += row
    if current:
        clues.append(current.rstrip("。"))
    return [text for text in clues if not re.search(r"[?？]", text)]


@dataclass
class Frame:
    scene: str = "idle"
    bounds: tuple | None = None
    colors: dict = field(default_factory=dict)
    clues: list = field(default_factory=list)
    raw: list = field(default_factory=list)
    result: tuple | None = None
    round_no: int | None = None
    pieces: list = field(default_factory=list)
    venue: str | None = None
    skill: str | None = None
    anchors: list = field(default_factory=list)
    detail: dict | None = None
    occupied: list = field(default_factory=list)


def read_detail(image, line):
    footer = line("detail_average", (.62,.786,.91,.86))
    match = re.fullmatch(r"所有藏品平均价值[:：]([\d,]+)", footer)
    if not match:
        return None
    average = number(match[1])
    track = image[205:771,1791:1794].min(axis=2)
    if np.mean(track > 85) < .95:
        return None
    prices = []
    shape = grade = None
    for i in range(6):
        dx,dy = 321*(i%2),195*(i//2)
        cells = image[199+dy:254+dy:11,1378+dx:1433+dx:11].min(axis=2)>150
        raw = line(f"candidate{i}",((1295+dx)/1920,(296+dy)/1080,(1440+dx)/1920,(336+dy)/1080))
        if not cells.any() and not raw:
            continue
        amount = number(raw)
        h,w = int(cells.any(axis=1).sum()),int(cells.any(axis=0).sum())
        if not amount or not h or not w or not cells[:h,:w].all():
            return None
        icon = image[244+dy:336+dy,1155+dx:1254+dx]
        hsv = cv2.cvtColor(icon,cv2.COLOR_BGR2HSV)
        hues = hsv[:,:,0][(hsv[:,:,1]>80)&(hsv[:,:,2]>80)]
        if len(hues)<100:
            return None
        premium = "S" if np.mean((hues>=10)&(hues<32))>.65 else "Z" if np.mean((hues<10)|(hues>=165))>.65 else None
        size = sorted((w,h))
        if not premium or (prices and (size!=shape or premium!=grade)):
            return None
        grade,shape = premium,size
        prices.append(amount)
    if prices and average and abs(sum(prices)/len(prices)-average)<=1:
        return dict(prices=sorted(set(prices)), size=shape, grade=grade)
    return None


BOARD_RECT = (267/1920, 237/1080, 1079/1920, 914/1080)


def board_colors(pic, *, include_anchors=False, include_cells=False):
    # A median over four inset patches resists pictograms in the center of a cell.
    hsv = cv2.cvtColor(pic, cv2.COLOR_BGR2HSV)
    counts = Counter()
    labels = {}
    grid = crop(hsv, *BOARD_RECT)
    h, w = grid.shape[:2]
    for row in range(10):
        for col in range(12):
            samples = [
                grid[int((row + y) * h / 10), int((col + x) * w / 12)]
                for x, y in (
                    (0.22, 0.24),
                    (0.77, 0.24),
                    (0.22, 0.76),
                    (0.77, 0.76),
                    (0.28, 0.50),
                )
            ]
            hue, s, v = np.median(samples, axis=0)
            grade = "empty"
            if s < 70 and v > 78:
                grade = "outline"
            elif s >= 62 and v >= 42:
                if 32 <= hue < 89:
                    grade = "C"
                elif 89 <= hue <= 130:
                    grade = "B"
                elif 130 < hue < 165:
                    grade = "A"
                elif 10 <= hue < 32:
                    grade = "S"
                elif hue >= 165 or hue < 10:
                    grade = "Z"
            counts[grade] += 1
            if grade != "empty":
                labels[row, col] = grade
    value = grid[:,:,2]

    def joins(r, c, nr, nc):
        # A divider is dark along most of the edge; an illustration can vary locally.
        if nr != r:
            y = round(max(nr,r)*h/10)
            band = value[y-4:y+5,round((c+.15)*w/12):round((c+.85)*w/12)]
        else:
            x = round(max(nc,c)*w/12)
            band = value[round((r+.15)*h/10):round((r+.85)*h/10),x-4:x+5].T
        return np.min(np.median(band,axis=1)) > 35

    remaining = set(labels)
    boxes = []
    anchors = []
    while remaining:
        first = remaining.pop()
        cells = [first]
        for r, c in cells:
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if (
                    (nr, nc) in remaining
                    and labels[nr, nc] == labels[first]
                    and joins(r, c, nr, nc)
                ):
                    remaining.remove((nr, nc))
                    cells.append((nr, nc))
        top, left = map(min, zip(*cells))
        bottom, right = map(max, zip(*cells))
        if (bottom - top + 1) * (right - left + 1) == len(cells):
            if len(cells) == 1:
                y,x = round(top*h/10),round(left*w/12)
                rim = value[y+2:y+9,x+10:x+53]
                if sum(np.std(rim,axis=1)>23) >= 3:
                    anchors.append((top,left,labels[first]))
                    continue
            boxes.append((top, left, bottom, right, labels[first]))
    if include_cells:
        return dict(counts), sorted(boxes), sorted(anchors), sorted(r*12+c for r,c in labels)
    if include_anchors:
        return dict(counts), sorted(boxes), sorted(anchors)
    return dict(counts), sorted(boxes)


class Reader:
    def __init__(self):
        from one_dragon.base.matcher.ocr.onnx_ocr_matcher import (
            OnnxOcrMatcher,
            OnnxOcrParam,
            get_final_file_list,
        )

        options = OnnxOcrParam()
        if not all(
            Path(name).is_file() for name in get_final_file_list(options.ocr_model_name)
        ):
            raise RuntimeError("请在一条龙的资源页准备 PP-OCRv6 模型")
        self.ocr = OnnxOcrMatcher(options)
        if not self.ocr.init_model():
            raise RuntimeError("一条龙 OCR 模型加载失败")
        self.cache = {}

    def words(self, image, region, key, *, detect=False):
        area = crop(image, *region).copy()
        if key == "bounds":
            b, g, r = cv2.split(area.astype(np.int16))
            blue = (b > r + 25) & (g > r + 8) & (b > 70)
            blue[:, int(area.shape[1] * 0.36) :] = False
            cols = np.where(blue.sum(axis=0) >= 2)[0]
            if len(cols):
                area[:, : cols[-1] + 3] = 15
            green = (g > r + 30) & (g > b + 30) & (g > 125)
            green[:, : int(area.shape[1] * 0.6)] = False
            cols = np.where(green.sum(axis=0) >= 3)[0]
            if len(cols):
                area[:, max(0, cols[0] - 1) :] = 15
            tinted = np.maximum.reduce([b, g, r]) - np.minimum.reduce([b, g, r]) > 32
            area[tinted] = 15
        if key in {"bounds", "value", "paid", "round", "heading", "resultlabel"}:
            # Trim flat borders so CTC sees a single text line.
            mono = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
            mask = mono < 50 if key in {"value", "paid"} else mono > 170
            yy, xx = np.where(mask)
            if len(xx) > 5:
                area = area[
                    max(0, yy.min() - 2) : yy.max() + 3,
                    max(0, xx.min() - 3) : xx.max() + 4,
                ]
        stamp = cv2.resize(area, (52, 16), interpolation=cv2.INTER_AREA)
        last = self.cache.get(key)
        if last is not None and np.array_equal(last[0], stamp):
            return last[1]
        if detect:
            # Return lines in reading order even when the OCR detector splits colored spans.
            spans = sorted(
                (
                    (box.y + box.h / 2, box.x, box.h, text)
                    for text, boxes in self.ocr.run_ocr(area, threshold=0.55).items()
                    for box in boxes
                ),
                key=lambda x: x[:2],
            )
            rows = []
            for y, x, h, text in spans:
                if not rows or y - rows[-1][0] > max(5, h * 0.58):
                    rows.append((y, []))
                rows[-1][1].append((x, text))
            result = [normalize("".join(t for _, t in sorted(row))) for _, row in rows]
        else:
            text = normalize(self.ocr.run_ocr_single_line(area, threshold=0.60))
            result = [text] if text else []
        self.cache[key] = stamp, result
        return result

    def read(self, image):
        f = Frame()
        if image is None or image.size == 0:
            return f
        h, w = image.shape[:2]
        if abs(w / h - 16 / 9) > 0.05:
            f.scene = "unsupported_aspect"
            return f
        image = cv2.resize(image, (1920, 1080), interpolation=cv2.INTER_AREA)

        def line(key, rect):
            text = "".join(self.words(image, rect, key))
            f.raw.append((key, text))
            return text

        close = image[49:83,1753:1831]
        if np.count_nonzero((close[:,:,2]>170)&(close[:,:,1]<100)&(close[:,:,0]<65))>300:
            if "可能为以下藏品" in line("detail_title",(.575,.035,.77,.095)):
                f.scene = "detail"
                f.detail = read_detail(image,line)
                return f

        # The translucent catalog leaves the live board's heading visible behind it.
        panel = crop(image, .686, .04, .735, .095)
        if np.mean((panel.min(axis=2) > 60) & (np.ptp(panel, axis=2) < 35)) > .60:
            title = line("catalog", (.583, .043, .663, .087))
            if "图鉴" in title or "筛选" in line("catalog_filter", (.905, .92, .963, .964)):
                f.scene = "catalog"
                return f
        label = line("heading", (0.309, 0.12, 0.388, 0.155))
        if "估值" not in label and "参考" not in label:
            strip = crop(image, 0, 0.811, 1, 0.83)
            b, g, r = cv2.split(strip)
            bright = (b < 90) & (g > 155) & (r > 185)
            centers = (0.256, 0.5, 0.744)
            marked = [x for x in centers if bright[:, round((x-.06)*strip.shape[1]):round((x+.06)*strip.shape[1])].mean() > 0.12]
            if len(marked) == 1 and "拍卖大亨" in line("lobby", (0.098, 0.029, 0.161, 0.064)):
                x = marked[0]
                name = line("venue", (x-.036, .532, x+.037, .564))
                f.scene = "lobby"
                if name in ("大众场", "新贵场", "富豪场"):
                    f.venue = name
                f.skill = line("skill", (.896, .691, .966, .724))
                return f
            label = line("resultlabel", (0.235, 0.41, 0.307, 0.437))
            if "价值" in label or "盲盒" in label:
                f.scene = "settlement"
                a = number(line("value", (0.228, 0.442, 0.316, 0.469)))
                b = number(line("paid", (0.342, 0.442, 0.432, 0.469)))
                if a is not None and a > 0 and b is not None:
                    f.result = a, b
            return f
        f.scene = "board"
        f.bounds = reference(line("bounds", (0.244, 0.153, 0.461, 0.195)))
        round_text = line("round", (0.354, 0.035, 0.465, 0.079))
        match = re.search(r"第(\d)回合", round_text)
        f.round_no = int(match[1]) if match else (5 if "最终" in round_text else None)
        # The yellow selected tab in the clue drawer is separate from purchasable cards.
        tabs = cv2.cvtColor(crop(image, 0.524, 0.025, 0.78, 0.092), cv2.COLOR_BGR2HSV)
        yellow = (
            (tabs[:, :, 0] > 18)
            & (tabs[:, :, 0] < 43)
            & (tabs[:, :, 1] > 125)
            & (tabs[:, :, 2] > 110)
        )
        if yellow.mean() > 0.13:
            f.scene = "drawer"
            if yellow[:, : tabs.shape[1] // 2].mean() > 0.15:
                rows = self.words(
                    image, (0.568, 0.137, 0.951, 0.905), "drawer", detect=True
                )
                f.raw.extend(("drawer", s) for s in rows)
                f.clues.extend(recorded_clues(rows))
            return f
        f.colors, f.pieces, f.anchors, f.occupied = board_colors(image, include_cells=True)
        for idx in range(3):
            top = 0.224 + idx * 0.205
            icon = crop(image, 0.879, top + 0.08, 0.943, top + 0.182)
            b, g, r = cv2.split(icon.astype(np.int16))
            if ((g > r + 42) & (g > b + 40) & (g > 90)).mean() < 0.06:
                continue
            rows = self.words(
                image, (0.702, top, 0.941, top + 0.113), f"card{idx}", detect=True
            )
            f.raw.extend((f"checked{idx}", s) for s in rows)
            text = checked_clue(rows)
            if text:
                f.clues.append(text)
        return f
