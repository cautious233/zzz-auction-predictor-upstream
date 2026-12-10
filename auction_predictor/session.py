import re
from dataclasses import asdict

from .cell_extent import infer_cells
from .estimate import clue_fields, count_evidence, predict, whole_box_range, totals_from_cell_average


class Session:
    def __init__(self, model):
        self.model = model
        self.clear()

    def clear(self):
        self.bounds = None
        self.colors = {}
        self.pieces = []
        self.anchors = []
        self.occupied = []
        self.item_prices = {}
        self.details = {}
        self.clues = {}
        self.quote = None
        self.round_no = None
        self.ended = False
        self.last_result = None
        self.last_key = None
        self.rank_candidates = {}
        self.waiting_ranks = {}
        self.rank_targets = {}

    def ingest(self, frame):
        if frame.scene == "detail":
            if frame.detail and not self.ended:
                d = frame.detail
                matches = [tuple(p) for p in self.pieces if p[4] in (d["grade"],"outline")
                           and sorted((p[2]-p[0]+1,p[3]-p[1]+1)) == d["size"]]
                if len(matches)==1 and matches[0][4]==d["grade"]:
                    self.details[matches[0]] = d["prices"]
                    if len(d["prices"])==1:
                        self.item_prices[matches[0]] = d["prices"][0]
                    else:
                        self.item_prices.pop(matches[0],None)
            return
        if frame.scene == "settlement":
            self.ended = True
            self.last_result = frame.result or self.last_result
            return
        if frame.scene not in ("board", "drawer"):
            return
        if self.ended or (frame.round_no == 1 and (self.round_no or 0) > 1):
            self.clear()
        self.round_no = frame.round_no or self.round_no
        for text in frame.clues:
            text = text.replace("级隆品", "级藏品").replace("总占格放", "总占格数")
            fields = clue_fields(text)
            if "平均单件价值" in text and "数值" not in fields:
                continue
            key = re.sub(r"[,。\s]", "", text).removeprefix("本场藏品的")
            # A three-digit fraction in a price can be a misread thousands separator.
            # Prefer a corroborating, explicitly grouped amount for the same sentence.
            amount = re.search(r"(?:均价|价值)(?:为|是|[:=])(\d{1,3})([.,])(\d{3})$", text)
            if amount:
                dotted = re.sub(r"(\d)[.,](\d{3})$", r"\1.\2", text)
                dotted_key = re.sub(r"[,。\s]", "", dotted).removeprefix("本场藏品的")
                if amount[2] == "." and dotted_key.replace(".", "") in self.clues:
                    continue
                if amount[2] == ",":
                    self.clues.pop(dotted_key, None)
            if key not in self.clues:
                if all(k in fields for k in ("分组", "对象", "指标", "数值")) and "随机" not in text:
                    signature = ("分组", "对象", "指标", "数值")
                    duplicate = next((old for old, clue in self.clues.items()
                                      if "随机" not in clue["文本"] and
                                      all(clue.get(k) == fields[k] for k in signature)), None)
                    if duplicate is not None:
                        if len(text) < len(self.clues[duplicate]["文本"]) and "为" in text:
                            self.clues[duplicate] = fields
                        continue
                self.clues[key] = fields
                if (
                    self.clues[key].get("筛选") in ("最高品质", "最高价值")
                    and self.pieces
                ):
                    self.waiting_ranks[key] = (
                        self.round_no,
                        {tuple(p) for p in self.pieces},
                    )
        if frame.bounds:
            self.bounds = frame.bounds
            if frame.colors:
                self.colors = frame.colors
                self.pieces = frame.pieces
                self.anchors = frame.anchors
                self.occupied = frame.occupied
                now = {tuple(p) for p in self.pieces}
                for key, (when, before) in list(self.waiting_ranks.items()):
                    if when != self.round_no:
                        self.waiting_ranks.pop(key)
                    elif now != before:
                        self.rank_candidates[key] = sorted(now - before)
                        added = now - before
                        price = self.clues[key].get("单件实价")
                        if price and len(added)==1 and not (before-now):
                            self.item_prices[next(iter(added))] = price
                        if len(added)==1 and not (before-now):
                            self.rank_targets[key] = next(iter(added))
                        self.waiting_ranks.pop(key)
        # A newly visible reference range is also game evidence. Animations in
        # the board, timer or bid list alone never replace an existing estimate.
        seen = {tuple(box) for box in self.pieces}
        prices = {p:v for p,v in self.item_prices.items() if p in seen}
        candidates = {p:tuple(v) for p,v in self.details.items() if p in seen}
        candidates.update({p:(value,) for p,value in prices.items()})
        evidence = list(self.clues.values())
        for clue_key, target in self.rank_targets.items():
            if target in seen and self.clues[clue_key].get("筛选")=="最高品质" and target[4] in ("C","B","A","S","Z"):
                if not any("CBASZ".index(g)>"CBASZ".index(target[4]) for g in self.colors if g in ("C","B","A","S","Z")):
                    evidence.append(clue_fields(f"本场藏品的最高品质为{target[4]}级"))
        key = (self.bounds, tuple(c["文本"] for c in evidence), self.round_no == 5, tuple(candidates.items()))
        if key != self.last_key and (whole_box_range(evidence) or totals_from_cell_average(evidence) or
                                     (frame.scene == "board" and frame.bounds and frame.colors)):
            estimate = predict(
                self.bounds,
                self.colors,
                evidence,
                self.model,
                final=self.round_no == 5,
                pieces=self.pieces,
                item_prices=candidates,
            )
            if estimate is not None:
                self.quote, self.last_key = estimate, key

    def snapshot(self):
        return {
            "bounds": self.bounds,
            "round": self.round_no,
            "colors": self.colors,
            "pieces": self.pieces,
            "clues": list(self.clues.values()),
            "rank_candidates": self.rank_candidates.copy(),
            "anchors": self.anchors,
            "cell_extent": infer_cells(self.colors, self.occupied, self.pieces, list(self.clues.values()), self.model),
            "item_price_candidates": [dict(box=list(p),prices=prices) for p,prices in self.details.items()],
            "size_evidence": count_evidence(self.clues.values(), self.pieces,self.anchors),
            "quote": asdict(self.quote) if self.quote else None,
            "result": self.last_result,
        }
