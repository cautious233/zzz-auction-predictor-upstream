import unittest
import numpy as np
from auction_predictor.clue_value import grade_context,rating
from auction_predictor.estimate import composition,clue_fields
from auction_predictor.matchmaking import MatchGate,decide,own_seat

class RecentChanges(unittest.TestCase):
    def rate(self,card,known=()):
        clues=[clue_fields(s) for s in known]
        return rating(card,clues,True,grade_context("富豪场",{},clues))
    def test_grade_value_and_complement(self):
        self.assertEqual(self.rate("显示所有C级藏品的轮廓")[0],0)
        self.assertGreater(self.rate("显示所有S级藏品的轮廓")[0],0)
        known=["所有藏品的总数量为35件",*[f"所有{g}级藏品的总数量为5件" for g in "BAS"]]
        level,_,why=self.rate("所有C级藏品的总数量为?件",known)
        self.assertGreaterEqual(level,3)
        self.assertIn("反推Z",why)
        self.assertEqual(self.rate("显示所有S级藏品的轮廓",["显示所有S级藏品的轮廓"])[0],0)
    def test_presence_consumes_an_outline_only_once(self):
        model={"grade_cells":[10,10,10,10,1],"cell_prices":[1,2,3,10,100]}
        words=[clue_fields("本场藏品的最高品质为Z")]
        before=composition({"outline":1},[],model)
        after=composition({"outline":1},words,model)
        self.assertGreater(after[0],before[0]);self.assertEqual(after[0],100)
        self.assertEqual(composition({"Z":1},words,model),composition({"Z":1},[],model))
    def test_unknowns_hold_and_two_frames(self):
        self.assertIsNone(own_seat(np.zeros((720,1280,3),dtype=np.uint8)))
        roles={"叶瞬光"};p=dict(kind="confirm",roles=["星见雅",None,"挽昼"],accept=(.58,.73),reject=(.43,.73))
        self.assertIsNone(decide(p,roles,roles,True))
        p["roles"][1]="叶瞬光"
        gate=MatchGate()
        self.assertFalse(gate.ready(p,decide(p,roles,roles,True)))
        self.assertTrue(gate.ready(p,decide(p,roles,roles,True)))
