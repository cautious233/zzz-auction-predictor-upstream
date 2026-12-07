import unittest

from zzz_auction.catalog import CollectibleCatalog
from zzz_auction.models import BoardItem, MatchState
from zzz_auction.community_predictor import AuctionPredictor


class EndgamePrefixTests(unittest.TestCase):
    def test_only_contiguous_terminal_layout_has_both_scenarios(self):
        catalog = CollectibleCatalog(venue="xingui")
        item = next(i for i in catalog.items if i.rows == i.cols == 1)
        board = [BoardItem(r0=n//12, r1=n//12, c0=n%12, c1=n%12, exact_item_id=item.item_id)
                 for n in range(93)]
        state = MatchState(round_num=5, board_items=board)
        result = AuctionPredictor(catalog, seed=12).predict(state, n_sim=100)
        self.assertTrue(result.visible_box_estimate)
        self.assertEqual(result.p25, item.value * 93)
        self.assertGreater(result.extra_items_iqr[0], result.p75)
        state.board_items[0] = BoardItem(r0=8, c0=1, r1=8, c1=1, exact_item_id=item.item_id)
        result = AuctionPredictor(catalog, seed=12).predict(state, n_sim=100)
        self.assertFalse(result.visible_box_estimate)
        self.assertIsNone(result.extra_items_iqr)
