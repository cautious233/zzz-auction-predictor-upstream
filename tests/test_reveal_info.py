import unittest
from auction_predictor.clue_value import rating

class RecommendationTests(unittest.TestCase):
    def assess(self,card,*known):
        return rating(card,[{"文本":w} for w in known],True)
    def test_combined_categories_and_partial_attributes(self):
        known="已揭示战术装备、收藏纪念品类下全部藏品的品质与品类信息"
        self.assertEqual(self.assess("显示收藏纪念类藏品的品质",known)[0],0)
        self.assertEqual(self.assess("显示收藏纪念类藏品的品质和轮廓",known)[2],"只新增轮廓")
        self.assertGreater(self.assess("显示工业物资类藏品的品质和轮廓",known)[0],2)
    def test_implicit_whole_and_alias(self):
        self.assertEqual(self.assess("显示纪念品轮廓●10.000","显示收藏纪念类藏品的轮廓")[0],0)
        self.assertGreater(self.assess("显示纪念品轮廓","随机显示1件收藏纪念类藏品的轮廓")[0],0)
    def test_unrecognized_group_and_grade_do_not_cover_everything(self):
        for clue in ("已揭示未知品类下全部藏品的品质和轮廓","已揭示所有S级藏品的品质和轮廓"):
            self.assertGreater(self.assess("显示收藏纪念类藏品的轮廓",clue)[0],0)
    def test_different_attributes_and_scope(self):
        self.assertGreater(self.assess("显示收藏纪念类藏品的完整信息","已揭示收藏纪念品类下全部藏品的品质和轮廓")[0],0)
        self.assertEqual(self.assess("随机显示3件藏品的品质","已揭示所有藏品的品质")[0],0)
        self.assertEqual(self.assess("随机1件最高品质藏品的占格数为2格","已揭示所有藏品的品质和轮廓、占格数")[0],2)
