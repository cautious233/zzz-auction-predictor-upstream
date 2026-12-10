import unittest
import numpy as np
from auction_predictor.hidden_scenarios import assign_categories,packing_checker,price_bins,ranked_scenarios
from auction_predictor.joint_inventory import facts


class HiddenScenariosTest(unittest.TestCase):
    def test_two_rectangles_cannot_reuse_same_gap(self):
        # Four free cells, but the isolated corner cannot belong to a domino.
        blocked=(1<<120)-1
        for index in (0,1,2,119):
            blocked^=1<<index
        pack=packing_checker(blocked,[1,2])
        self.assertTrue(pack((2,1,1)))
        self.assertFalse(pack((2,2)))

    def test_price_outlier_does_not_move_peak_band(self):
        common=np.array([3100000,3110000,3160000,3500000])
        for prices in (common,np.append(common,18000000)):
            bins,edges,peak=price_bins(prices)
            i=np.argmax(bins)
            self.assertEqual((edges[i],edges[i+1],peak),(3000000,3250000,3110000))
            self.assertEqual(sum(bins),len(prices))

    def test_common_layout_outranks_expensive_one(self):
        ranks=ranked_scenarios([50,60,1000],np.array([.4,.5,.1]),[(2,2,3),(2,3,5),(4,1,6)])
        self.assertEqual(ranks[0]['label'],'暗区最高 A 级')
        self.assertAlmostEqual(ranks[0]['probability'],.9)
        self.assertEqual(ranks[0]['box_median'],60)

    def test_conditional_category_accounts_for_probability(self):
        known=np.array([-1,-1,1])
        allowed=np.ones((3,2),dtype=bool)
        cat,logp=assign_categories(np.random.default_rng(42),known,allowed,{0:{2}})
        self.assertEqual(cat.tolist(),[0,0,1])
        self.assertAlmostEqual(np.exp(logp),.25)

    def test_max_grade_ocr_forms(self):
        for text in ('本场藏品的最高品质为S','本场藏品的最高品质为S级'):
            self.assertEqual(facts([{'文本':text}])[2],3)
