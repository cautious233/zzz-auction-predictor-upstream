import unittest

from auction_predictor.estimate import clue_fields, predict, venue_estimator
from auction_predictor.inverse_prices import WHOLE, amounts, describe, infer_averages
from auction_predictor.reader import Frame
from auction_predictor.session import Session


def clues(*words):
    return [clue_fields(w) for w in words]


class AverageInversionTests(unittest.TestCase):
    four = "所有占格恰好为4格的藏品,其平均单件价值为249,171.43"
    cell = "所有藏品占格每格的均价为60,376.42"

    def test_rounding_ties_and_precision(self):
        self.assertEqual(amounts("12.5", 1000), (12450, 12500))
        self.assertEqual(amounts("12.50", 1000), (12500,))

    def test_other_shapes_rule_out_larger_solutions(self):
        key = ("占格","4")
        before = infer_averages(clues(self.four), {}, [])
        self.assertEqual([r[0] for r in before[key]], [7,14,21,28])
        others = [(y,0,y,11,"A") for y in range(5)] + [(5,0,5,4,"B")]
        after = infer_averages(clues(self.four,self.four), {}, others)
        self.assertEqual(after[key], ((7,28,1744200),))

    def test_live_quote_locks_only_after_board_rules_out_53(self):
        session = Session(venue_estimator("富豪场"))
        first = Frame("board",(200000,10000000),{"A":32},clues=[self.cell],round_no=5)
        session.ingest(first)
        self.assertEqual(session.snapshot()["average_deductions"][0]["candidates"],2)
        second = Frame("board",first.bounds,{"A":64},round_no=5)
        session.ingest(second)
        old = session.quote
        self.assertEqual((old.low,old.bid,old.high),(6399900,)*3)
        self.assertEqual(old.deductions[0]["cells"],106)
        session.ingest(second)
        self.assertIs(session.quote,old)

    def test_both_means_share_a_subtotal(self):
        data = clues("所有藏品的平均单件价值为150.00","所有藏品占格每格的均价为50.00","所有藏品的总数量为2")
        self.assertEqual(infer_averages(data,{},[])[WHOLE],((2,6,300),))
        self.assertFalse(infer_averages([*data,*clues("所有藏品的总占格数为5")],{},[])[WHOLE])

    def test_complement_and_last_item(self):
        words = ["所有藏品的总数量为6","所有Z级藏品的平均单件价值为125.00"]
        words += [f"所有{grade}级藏品的总数量为1" for grade in "CBAS"]
        box=(0,0,0,0,"Z")
        domains=infer_averages(clues(*words),{},[box],prices={box:[100]})
        self.assertEqual(domains["品质","Z"],((2,None,250),))
        self.assertEqual(describe(domains,{box:[100]},[box],{})[0]["remaining_price"],150)

    def test_overlapping_partitions_and_contradictory_item_prices(self):
        data=clues("所有藏品的总数量为2","所有Z级藏品的总数量为2","所有Z级藏品的平均单件价值为125.00",
                   "所有工业物资类藏品的总数量为2","所有工业物资类藏品的平均单件价值为125.00")
        boxes=[(0,x,0,x,"Z") for x in (0,1)]
        cats=dict.fromkeys(boxes,"工业物资")
        self.assertEqual(predict(None,{},data,{},pieces=boxes,board_categories=cats).bid,250)
        prices=dict.fromkeys(boxes,(50,100))
        self.assertIsNone(predict(None,{},data,{},pieces=boxes,item_prices=prices,board_categories=cats))

    def test_contradiction_keeps_previous_quote_and_marks_it(self):
        session=Session(venue_estimator("富豪场"))
        session.ingest(Frame("board",(200000,10000000),{"A":64},clues=[self.cell],round_no=5))
        old=session.quote
        session.ingest(Frame("drawer",clues=["所有藏品的总占格数为53"]))
        self.assertIs(session.quote,old)
        self.assertIn("冲突",session.snapshot()["average_status"])
