import unittest
from dataclasses import asdict
from auction_predictor.estimate import clue_fields, peak_band, predict, venue_estimator
from auction_predictor.joint_inventory import profile_for, partitions
class JointTest(unittest.TestCase):
    def run_board(self,words,colors,pieces,details=None,**kw):
        cfg=profile_for("富豪场","联合库存（实验）")
        return predict([100,7000000],colors,[clue_fields(x) for x in words],
                       dict(venue_estimator("富豪场"),inventory=cfg),pieces=pieces,
                       item_prices=details or {},**kw)
    def test_same_group_overlaps(self):
        p=(0,0,0,1,"A")
        words=["所有藏品的总数量为1件","所有藏品的总占格数为2格",
               "所有A级藏品的总价值为125,000","工业物资类藏品的总价值为125,000"]
        q=self.run_board(words,{"A":2,"empty":118},[p],{p:[125000]},board_categories={p:"工业物资"})
        self.assertEqual((q.mean,q.low,q.high),(125000,125000,125000))
        self.assertEqual(q.posterior["hidden_probability"],0)
        self.assertEqual(peak_band(asdict(q))[2:],(125000,1.0))
    def test_only_hidden_grade_can_fill(self):
        p=(0,0,0,0,"A")
        words=["所有藏品的总数量为2件","所有藏品的总占格数为2格","所有Z级藏品的总数量为1件",
               "所有Z级藏品的总占格数为1格","所有Z级藏品的总价值为800,000"]
        words += [f"已揭示所有{g}级藏品的品质和轮廓" for g in "CBAS"]
        q=self.run_board(words,{"A":1,"empty":119},[p],{p:[25000]})
        self.assertEqual(q.mean,825000);self.assertEqual(q.posterior["hidden_mean"],800000)
        self.assertEqual(q.posterior["hidden_probability"],1)
    def test_conflicting_count(self):
        words=["所有藏品的总数量为1件","所有藏品的总数量为2件"]
        q=self.run_board(words,{"A":1,"empty":119},[(0,0,0,0,"A")])
        self.assertIn("冲突",q.posterior["fallback"])
    def test_partition(self):
        z=partitions((.5,.5))
        self.assertEqual(z[2,3],.5);self.assertEqual(z[3,2],0)
    def test_unseen_venue(self):
        self.assertIn("未校准",profile_for("大众场","联合库存（实验）")["label"])
