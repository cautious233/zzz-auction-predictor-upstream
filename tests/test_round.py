import unittest
import sqlite3
import tempfile
from pathlib import Path
import math
import numpy as np

from auction_predictor.estimate import (
    clue_fields,
    conditioned_location,
    count_evidence,
    load_model,
    price_floor,
    predict,
    venue_estimator,
)
from auction_predictor.reader import Frame, reference, premium_rectangles
from auction_predictor.session import Session
from auction_predictor.samples import GameSamples


class RoundChecks(unittest.TestCase):
    def test_illustration_and_neighboring_premium_frames(self):
        hsv = np.zeros((677,812,3),dtype=np.uint8)
        hsv[206:405,476:606]=(2,235,190)
        hsv[250:335,498:589]=(97,190,200)
        hsv[206:405,612:742]=(2,235,190)
        found=premium_rectangles(hsv)
        self.assertEqual(set(found),{(3,7,5,8,"Z"),(3,9,5,10,"Z")})

    def test_ambiguous_detail_can_only_support_one_item(self):
        s=Session(load_model())
        boxes=[(0,0,1,1,"Z"),(3,0,4,1,"outline")]
        board=Frame("board",(10000,9000000),{"Z":4,"outline":4},round_no=3,pieces=boxes)
        detail=Frame("detail",detail=dict(size=[2,2],grade="Z",prices=[4000000]))
        s.ingest(board)
        s.ingest(detail)
        s.ingest(detail)
        s.ingest(board)
        self.assertEqual(s.details,{})
        self.assertEqual(len(s.unlocated_details),1)
        self.assertGreaterEqual(s.quote.low,4000000)
        board.pieces=boxes[:1]
        s.ingest(board)
        s.ingest(detail)
        s.ingest(board)
        self.assertLess(s.quote.low,8000000)
        self.assertEqual(s.details[boxes[0]],[4000000])

    def test_full_board_rates_are_arithmetic_expectations(self):
        model=load_model()
        loc=conditioned_location({"A":120},[],[],model,(4800000,4800000))
        self.assertAlmostEqual(math.exp(loc+model["scatter"]**2/2)*1e6,4800000)
        self.assertEqual(clue_fields("工业物资藏品的平均单件价值为33341.67")["对象"],"工业物资")

    def test_entire_box_lock_and_partial_group(self):
        s = Session(load_model())
        for subject in ("所有藏品", "本场藏品"):
            s.clear()
            s.ingest(Frame(scene="drawer", clues=[subject+"的总价值为4,665,550"]))
            self.assertEqual((s.quote.low,s.quote.mean,s.quote.upper),(4665550,)*3)
        s.clear()
        s.ingest(Frame(scene="drawer",clues=["所有藏品的总数量为3件","所有藏品的平均单件价值为100.33"]))
        self.assertEqual(s.quote.mean,301)
        s.clear()
        s.ingest(Frame(scene="drawer",clues=["所有S级藏品的总价值为300"]))
        self.assertIsNone(s.quote)

    def test_rich_venue_early_and_final(self):
        for history in ([], [4573900]):
            s=Session(venue_estimator("富豪场", history))
            for rd in (1,5):
                s.ingest(Frame("board",(562900,10010550),{"A":2},round_no=rd))
                self.assertIsNotNone(s.quote)
                self.assertGreater(max(s.quote.bins), 2*min(s.quote.bins))
                if history:
                    self.assertIn("参考1局", s.quote.basis)

    def test_whole_box_displayed_cell_average(self):
        session = Session(venue_estimator("富豪场"))
        session.ingest(Frame(scene="drawer", clues=["所有藏品占格每格的均价为73,188.17"]))
        self.assertEqual((session.quote.low,session.quote.mean,session.quote.upper),(6806500,)*3)
        session.clear()
        session.ingest(Frame(scene="drawer", clues=["所有S级藏品占格每格的均价为73,188.17"]))
        self.assertIsNone(session.quote)

    def test_wide_reference_with_quantity_and_grade_clues(self):
        model = venue_estimator("富豪场",[4573900])
        board = Frame("board",(417200,92690000),{"A":5,"Z":2,"outline":5},round_no=3)
        quotes = []
        for texts in ([], ["所有Z级藏品的总占格数为6格"], ["所有A级藏品的总数量为18件"],
                      ["所有藏品的总数量为38件"]):
            session = Session(model)
            board.clues = texts
            session.ingest(board)
            quotes.append(session.quote.mean)
        self.assertEqual(len(set(quotes)), 4)
        self.assertLess(max(quotes),10000000)

    def test_uniquely_identified_premium(self):
        s=Session(load_model())
        board=Frame("board",(10000,6000000),{"Z":2},round_no=5,pieces=[(0,0,0,1,"Z")])
        s.ingest(board)
        before=s.quote
        s.ingest(Frame(scene="detail",detail=dict(size=[1,2],grade="Z",prices=[2800000])))
        s.ingest(board)
        self.assertGreater(s.quote.mean,before.mean)
        self.assertGreaterEqual(s.quote.low,2800000)

    def test_settlement_animation_produces_one_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.db"
            samples = GameSamples(path)
            bounds = (100, 1000)
            def observe(scene, t, result=None):
                samples.observe(Frame(scene, bounds, result=result, round_no=5), "大众场", bounds, t)
            observe("board", 0)
            for t, value in [(1, 150), (2, 250), (3, 800), (4, 800), (5, 800)]:
                observe("settlement", t, (value, 650))
            self.assertEqual(samples.fractions("大众场"), [])
            observe("lobby", 6)
            self.assertEqual(samples.fractions("大众场"), [700 / 900])
            observe("board", 10)
            observe("settlement", 11, (300, 500))
            observe("lobby", 12)
            db = sqlite3.connect(path)
            try:
                self.assertEqual(db.execute("SELECT value,status FROM game_results ORDER BY rowid").fetchall(),
                                 [(800, "confirmed"), (300, "pending")])
            finally:
                db.close()

    def test_equivalent_clues_and_conflicting_values(self):
        s = Session(None)
        s.ingest(Frame("drawer", clues=["所有S级隆品的总占格放为24格", "所有S级藏品的总占格数为24格",
                                      "所有S级藏品的总占格数为26格", "所有占格恰好为4相的筋平均单件价值"]))
        self.assertEqual(len(s.clues), 2)

    def test_final_refines_same_distribution(self):
        s = Session(load_model())
        board = Frame("board", (714380, 1475300), {"B": 31, "C": 26, "empty": 63}, round_no=3)
        s.ingest(board)
        before = s.quote
        board.round_no = 5
        s.ingest(board)
        after = s.quote
        self.assertEqual((sum(before.bins), sum(after.bins)), (1024, 3000))
        self.assertEqual((before.bid, before.low, before.high, before.upper, before.bin_edges),
                         (after.bid, after.low, after.high, after.upper, after.bin_edges))
        s.ingest(board)
        self.assertIs(s.quote, after)

    def test_currency_and_group_arithmetic(self):
        self.assertEqual(reference("5，400 ～ 26,500"), (5400, 26500))
        self.assertIsNone(reference("5,4 ~ 26,500"))
        avg = clue_fields("所有占格恰好为6格的藏品,其平均单件价值为34,222.33")
        self.assertEqual(count_evidence([avg], [])["6"]["至少有"], 3)
        self.assertGreaterEqual(price_floor([avg]), 102666)
        draw = clue_fields("随机显示1件占格最多藏品的品类")
        self.assertEqual(
            (draw["揭示件数"], draw["筛选"], draw["属性"]), (1, "占格最多", ["品类"])
        )
        self.assertNotIn("数值", clue_fields("总价值为5,4"))

    def test_pending_evidence_preserves_quote(self):
        s = Session(load_model())
        board = Frame("board", (400000, 4000000), {"C": 50, "empty": 70}, round_no=4)
        s.ingest(board)
        initial = s.quote
        self.assertEqual(sum(initial.bins), 1024)
        s.ingest(Frame("drawer", clues=["所有A级藏品的总数量为4件"]))
        self.assertEqual(len(s.clues), 1)
        self.assertIs(s.quote, initial)
        s.ingest(board)
        self.assertIsNot(s.quote, initial)
        stable = s.quote
        s.ingest(Frame("board", colors={"empty": 120}))
        self.assertIs(s.quote, stable)
        self.assertEqual(s.colors, board.colors)
        s.ingest(board)
        self.assertIs(s.quote, stable)
        s.ingest(Frame("settlement", result=(2000000, 1900000)))
        s.ingest(Frame("board", (5000, 25000), {"C": 12, "empty": 108}, round_no=1))
        self.assertFalse(s.clues)
        self.assertIsNone(s.last_result)

    def test_catalog_alias_and_visible_subset_respect_the_group_total(self):
        model=load_model()
        pieces=[(0,0,2,2,"S"),(4,0,6,2,"S"),(0,4,0,5,"Z")]
        clues=[clue_fields("服饰日用类藏品的总价值为1,450,750")]
        inputs=((500000,10000000),{"S":18,"Z":2},clues,model)
        unlinked=predict(*inputs,pieces=pieces,item_prices={pieces[-1]:(850000,1150000)})
        linked=predict(*inputs,pieces=pieces,item_prices={pieces[-1]:(850000,1150000)},
                       item_categories={pieces[-1]:"日用服饰"})
        self.assertLess(linked.mean,unlinked.mean)
        richer=dict(model,cell_prices=[p*2 for p in model["cell_prices"]])
        inputs=(*inputs[:3],richer)
        capped=predict(*inputs,pieces=pieces,board_categories={p:"日用服饰" for p in pieces})
        baseline=predict(*inputs,pieces=pieces)
        self.assertLess(capped.mean,baseline.mean)
        self.assertGreaterEqual(capped.low,1450750)

    def test_single_cell_mean_supports_seventeen_items(self):
        clues=[clue_fields("所有占格恰好为1格的藏品,其平均单件价值为130,644.12")]
        self.assertEqual(count_evidence(clues,[])["1"]["至少有"],17)
