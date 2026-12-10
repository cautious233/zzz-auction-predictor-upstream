import tempfile,unittest
from pathlib import Path
from auction_predictor.board_overlay import ExtentDisplay
from auction_predictor.clue_value import rating
from auction_predictor.cell_extent import infer_cells
from auction_predictor.estimate import clue_fields,load_model

class CardBoardRegression(unittest.TestCase):
    def test_group_evidence(self):
        def grade(text,*known):
            return rating(text,[clue_fields(k) for k in known],True)
        self.assertEqual(grade("所有S级藏品的平均价值为?","所有S级藏品的总数量为0件")[0],0)
        self.assertEqual(grade("所有S级藏品的平均价值为?","所有S级藏品的总数量为5件")[0],3)
        self.assertEqual(grade("所有S级藏品的平均价值为?","所有S级藏品的总价值为50,000")[0],1)
        self.assertEqual(grade("显示珠宝饰品类藏品的轮廓","已揭示珠宝饰品品类下全部藏品的品质和轮廓")[0],0)
        self.assertGreater(grade("所有S级藏品的总数量为?件",*[f"所有{g}级藏品的总数量为4件" for g in "CBA"])[0],2)

    def test_stabilized_outline(self):
        d=ExtentDisplay()
        s=lambda n:dict(total=n,footprint=list(range(n)),row_implied=[],projected=[])
        for time,n,want in ((0,98,98),(.5,110,98),(1,98,98),(1.5,110,98),(2,110,110)):
            self.assertEqual(d.observe('board',s(n),('a',),time)['total'],want)
        self.assertEqual(d.observe('board',s(100),('b',),2.1)['total'],100)
        self.assertEqual(d.observe('idle',None,None,2.3)['total'],100)
        self.assertIsNone(d.observe('catalog',None,None,2.4))

    def test_exact_total_and_confidence(self):
        r=infer_cells({"S":2,"A":1},{0,1,2},[(0,0,0,1,"S"),(0,2,0,2,"A")],
                      [clue_fields("所有藏品的总数量为2件")],load_model())
        self.assertEqual((r["total"],r["low"],r["high"],r["confidence"]),(3,3,3,"高"))
