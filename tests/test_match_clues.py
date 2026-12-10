import unittest
from unittest.mock import patch

import numpy as np
from auction_predictor.clue_value import rating
from auction_predictor.controls import win_key
from auction_predictor.estimate import clue_fields, closed_inventory
from auction_predictor.matchmaking import MatchGate, anchor, decide, inspect_match, portrait, signature


class MatchClueTests(unittest.TestCase):
    def test_weights_use_group_scope_and_known_clues(self):
        known=[{"文本":"所有占格恰好为4格的藏品,其平均单件价值为482,825"}]
        self.assertEqual(rating("所有占格恰好为4格的藏品,其平均单件价值为?",known,True)[0],0)
        self.assertGreater(rating("所有占格恰好为6格的藏品,其平均单件价值为?",known,True)[0],0)
        self.assertGreater(rating("随机显示5件藏品的轮廓")[0],rating("随机显示1件藏品的轮廓")[0])
        self.assertEqual(rating("所有藏品的平均价值为?",[{"文本":"所有藏品的总数量为24件"}],True)[0],4)

    def test_fully_identified_group_no_overlap(self):
        pieces=[(0,0,0,0,"A"),(0,1,0,1,"A"),(0,2,0,2,"B")]
        clues=[clue_fields(s) for s in ["所有藏品的总数量为3件","所有A级藏品的平均价值为500"]]
        self.assertEqual(closed_inventory({"A":2,"B":1,"empty":117},pieces,clues,{"A":400,"B":300},{pieces[0]:[200]},{}),(1000,300,2))
        self.assertIsNone(closed_inventory({"A":1,"B":2,"empty":117},pieces,clues,{"A":400,"B":300},{},{}))

    def test_calibrated_confirmation(self):
        image=np.random.default_rng(558).integers(0,256,(720,1280,3),dtype=np.uint8)
        # Large stable features which survive portrait downsampling.
        image=np.repeat(np.repeat(image[::6,::6],6,axis=0),6,axis=1)[:720,:1280].copy()
        slots=[(.2,.4),(.4,.4),(.6,.4)]
        names=["星见雅","挽昼","卡芙卡"]
        controls=[(.50,.2),(.65,.8),(.35,.8)]
        layout=dict(slots=slots,samples={n:[signature(portrait(image,*p))] for n,p in zip(names,slots)},
                    anchors=[[*p,signature(anchor(image,*p))] for p in controls])
        info=inspect_match(None,image,"idle",layout)
        self.assertEqual(info["roles"],names)
        self.assertEqual(decide(info,{"星见雅"},{"南宫羽"},True),"reject")
        self.assertEqual(decide(info,set(),{"南宫羽"},True),"accept")
        self.assertIsNone(decide(info,set(),{"卡芙卡"},True))
        self.assertIsNone(inspect_match(None,image,"board",layout))
        gate=MatchGate()
        self.assertFalse(gate.ready(info,"reject"))
        self.assertTrue(gate.ready(info,"reject"))
        gate.fired="confirm"
        self.assertFalse(gate.ready(info,"reject"))
        del layout["samples"]["挽昼"]
        unknown=inspect_match(None,image,"idle",layout)
        self.assertIsNone(decide(unknown,set(),{"南宫羽"},True))
        with patch("auction_predictor.matchmaking.normalized_words",return_value=[]):
            self.assertIsNone(inspect_match(None,np.zeros_like(image),"idle",layout))

    def test_ocr_names_must_belong_to_opponents(self):
        words=[("匹配确认",.5,.2),("确认",.6,.8),("拒绝",.4,.8),("自己的角色星见雅",.2,.4),
               ("对手1挽昼",.4,.4),("对手2南宫羽",.6,.4),("对手3卡芙卡",.8,.4)]
        with patch("auction_predictor.matchmaking.normalized_words", return_value=words):
            info=inspect_match(None,None,"idle",{})
        self.assertEqual(info["roles"],["挽昼","南宫羽","卡芙卡"])
        self.assertEqual(decide(info,{"星见雅"},{"星见雅"},True),"accept")
        self.assertIsNone(decide(info,set(),set(),True))

    def test_editable_keys(self):
        self.assertEqual(win_key("Ctrl+Alt+M"),(0x4003,ord("M")))
        self.assertEqual(win_key("F12"),(0x4000,0x7b))
        with self.assertRaises(ValueError):win_key("F")
