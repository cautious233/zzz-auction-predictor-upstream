import unittest

from auction_predictor.estimate import (
    clue_fields,
    count_evidence,
    load_model,
    price_floor,
)
from auction_predictor.reader import Frame, reference
from auction_predictor.session import Session


class RoundChecks(unittest.TestCase):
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
