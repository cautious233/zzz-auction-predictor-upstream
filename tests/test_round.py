import unittest
import sqlite3
import tempfile
from pathlib import Path

from auction_predictor.estimate import (
    clue_fields,
    count_evidence,
    load_model,
    price_floor,
)
from auction_predictor.reader import Frame, reference
from auction_predictor.session import Session
from auction_predictor.samples import GameSamples


class RoundChecks(unittest.TestCase):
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
