import re
from dataclasses import asdict

from .estimate import clue_fields, count_evidence, predict


class Session:
    def __init__(self, model):
        self.model = model
        self.clear()

    def clear(self):
        self.bounds = None
        self.colors = {}
        self.pieces = []
        self.clues = {}
        self.quote = None
        self.round_no = None
        self.ended = False
        self.last_result = None
        self.last_key = None
        self.rank_candidates = {}
        self.waiting_ranks = {}

    def ingest(self, frame):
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
                now = {tuple(p) for p in self.pieces}
                for key, (when, before) in list(self.waiting_ranks.items()):
                    if when != self.round_no:
                        self.waiting_ranks.pop(key)
                    elif now != before:
                        self.rank_candidates[key] = sorted(now - before)
                        self.waiting_ranks.pop(key)
        # A newly visible reference range is also game evidence. Animations in
        # the board, timer or bid list alone never replace an existing estimate.
        key = (self.bounds, tuple(self.clues), self.round_no == 5)
        if (
            key != self.last_key
            and frame.scene == "board"
            and frame.bounds
            and frame.colors
        ):
            estimate = predict(
                self.bounds,
                self.colors,
                self.clues.values(),
                self.model,
                final=self.round_no == 5,
                pieces=self.pieces,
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
            "size_evidence": count_evidence(self.clues.values(), self.pieces),
            "quote": asdict(self.quote) if self.quote else None,
            "result": self.last_result,
        }
