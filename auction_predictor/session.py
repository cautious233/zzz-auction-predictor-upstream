import re
from dataclasses import asdict

from .cell_extent import cell_average_options, feasible_counts, infer_cells, tail_prefix
from .estimate import clue_fields, count_evidence, predict, whole_box_range
from .inverse_prices import describe, infer_averages
from .reader import same_glyph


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
        self.known_tail = set()
        self.seen_cells = set()
        self.item_prices = {}
        self.details = {}
        self.item_categories = {}
        self.unlocated_details = {}
        self.quoted_unlocated = []
        self.category_glyphs = {}
        self.board_categories = {}
        self.clues = {}
        self.quote = None
        self.round_no = None
        self.ended = False
        self.last_result = None
        self.last_key = None
        self.inverse_status = ""
        self.current_deductions = []
        self.rank_candidates = {}
        self.waiting_ranks = {}
        self.rank_targets = {}

    def ingest(self, frame, skill_evidence=()):
        if frame.scene == "detail":
            if frame.detail and not self.ended:
                d = frame.detail
                if d.get("glyph") and d.get("category"):
                    self.category_glyphs[d["category"]] = d["glyph"]
                matches = [tuple(p) for p in (frame.pieces or self.pieces) if p[4] in (d["grade"],"outline")
                           and sorted((p[2]-p[0]+1,p[3]-p[1]+1)) == d["size"]]
                if len(matches)==1 and matches[0][4]==d["grade"]:
                    self.details[matches[0]] = d["prices"]
                    if d.get("category"):
                        self.item_categories[matches[0]] = d["category"]
                    if len(set(d["prices"]))==1:
                        self.item_prices[matches[0]] = d["prices"][0]
                    else:
                        self.item_prices.pop(matches[0],None)
                elif any(p[4]==d["grade"] for p in matches):
                    # One inspected piece is proven. Repeated views of the
                    # same grade/size do not prove a second distinct item.
                    shape = (d["grade"], *d["size"])
                    minimum = min(d["prices"])
                    previous = self.unlocated_details.get(shape)
                    if previous is None or minimum > previous["minimum"]:
                        self.unlocated_details[shape] = dict(grade=d["grade"],size=d["size"],
                                                              minimum=minimum,category=d.get("category"))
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
            if "平均单件价" in text and "数值" not in fields:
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
                self.occupied = frame.occupied or sorted(
                    {12*r+c for y,x,yy,xx,_ in self.pieces for r in range(y,yy+1) for c in range(x,xx+1)}
                    | {12*r+c for r,c,_ in self.anchors}
                )
                self.seen_cells.update(self.occupied)
                self.known_tail = tail_prefix(self.seen_cells)
                now = {tuple(p) for p in self.pieces}
                for box, glyph in frame.glyphs.items():
                    names = [name for name, template in self.category_glyphs.items() if same_glyph(template,glyph)]
                    if len(names) == 1:
                        self.board_categories[tuple(box)] = names[0]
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
        for p in seen:
            outline=(*p[:4],"outline")
            if p[4]!="outline" and outline in self.item_prices:
                self.item_prices.setdefault(p,self.item_prices[outline])
        prices = {p:v for p,v in self.item_prices.items() if p in seen}
        candidates = {p:tuple(v) for p,v in self.details.items() if p in seen}
        candidates.update({p:(value,) for p,value in prices.items()})
        def shape_of(p):
            return (p[4], *sorted((p[2]-p[0]+1,p[3]-p[1]+1)))
        possible = {shape_of(p) for p in seen} - {shape_of(p) for p in candidates}
        unlocated = [d for shape,d in self.unlocated_details.items() if shape in possible]
        categories = {p: self.item_categories[p] for p in candidates if p in self.item_categories}
        board_categories = {p:name for p,name in self.board_categories.items() if p in seen}
        evidence = list(self.clues.values())
        evidence.extend(clue_fields(word) for word in skill_evidence if word not in {c["文本"] for c in evidence})
        for clue_key, target in self.rank_targets.items():
            if target in seen and self.clues[clue_key].get("筛选")=="最高品质" and target[4] in ("C","B","A","S","Z"):
                if not any("CBASZ".index(g)>"CBASZ".index(target[4]) for g in self.colors if g in ("C","B","A","S","Z")):
                    evidence.append(clue_fields(f"本场藏品的最高品质为{target[4]}级"))
        options = cell_average_options(evidence)
        extra = len(self.known_tail.difference(self.occupied))
        counts = tuple(sorted(feasible_counts(self.colors, self.pieces, evidence, options, extra)[0])) if options else ()
        domains=infer_averages(evidence,self.colors,self.pieces,extra,candidates,{**board_categories,**categories})
        # Completing the entire stated inventory adds evidence even within a round.
        closed_boxes = ()
        if self.pieces and any(c.get("范围")=="全仓" and c.get("指标") in ("总数量","总数")
                               and c.get("数值")==str(len(self.pieces)) for c in evidence):
            if all(p[4] in "CBASZ" for p in seen):
                closed_boxes = (tuple(sorted(seen)),tuple(sorted(self.colors.items())))
        key = (tuple(domains.items()),frozenset(self.known_tail), closed_boxes, counts, self.bounds, tuple(c["文本"] for c in evidence), self.round_no == 5,
               tuple(candidates.items()), tuple(categories.items()), tuple(board_categories.items()),
               tuple((d["grade"],tuple(d["size"]),d["minimum"],d["category"]) for d in unlocated))
        if key != self.last_key and (whole_box_range(evidence) or options or (domains and self.colors and self.bounds) or
                                     (frame.scene == "board" and frame.bounds and frame.colors)):
            estimate = predict(
                self.bounds,
                self.colors,
                evidence,
                self.model,
                final=self.round_no == 5,
                pieces=self.pieces,
                item_prices=candidates,
                item_categories=categories,
                board_categories=board_categories,
                unlocated=unlocated,
                extra_occupied=extra,
                occupied_cells=self.occupied,
                inverse_domains=domains,
            )
            if estimate is not None:
                self.quote, self.last_key = estimate, key
                self.quoted_unlocated = unlocated
                self.current_deductions = estimate.deductions or []
                self.inverse_status = ""
            elif domains:
                self.current_deductions = describe(domains,candidates,self.pieces,{**board_categories,**categories})
                self.inverse_status = "均价与盘面约束冲突" if not all(domains.values()) else "暂未采到满足全部约束的组合"
                if self.quote:
                    self.inverse_status += "，暂保留上次报价"
                self.last_key = key

    def snapshot(self):
        visible_boxes = {tuple(p) for p in self.pieces}
        observed_prices={**self.details, **{p:[v] for p,v in self.item_prices.items()}}
        return {
            "bounds": self.bounds,
            "round": self.round_no,
            "colors": self.colors,
            "pieces": self.pieces,
            "clues": list(self.clues.values()),
            "rank_candidates": self.rank_candidates.copy(),
            "anchors": self.anchors,
            "cell_extent": infer_cells(self.colors, self.occupied, self.pieces, list(self.clues.values()), self.model, self.known_tail),
            "item_price_candidates": [dict(box=list(p),prices=prices,category=self.item_categories.get(p)) for p,prices in observed_prices.items() if p in visible_boxes],
            "board_categories": [dict(box=list(p),category=c) for p,c in self.board_categories.items() if p in visible_boxes],
            "unlocated_price_observations": self.quoted_unlocated,
            "size_evidence": count_evidence(self.clues.values(), self.pieces,self.anchors),
            "quote": asdict(self.quote) if self.quote else None,
            "average_deductions": self.current_deductions,
            "average_status": self.inverse_status,
            "result": self.last_result,
        }
