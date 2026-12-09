import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from zzz_auction import server
from zzz_auction.catalog import CollectibleCatalog
from zzz_auction.community_predictor import AuctionPredictor, NoRankSamples
from zzz_auction.models import BoardItem, MatchState, StatRow
from zzz_auction.vision import MatchStateTracker


class ReviewRegressions(unittest.TestCase):
    def setUp(self):
        self.catalog = CollectibleCatalog(venue="dazhong")
        self.predictor = AuctionPredictor(self.catalog, seed=12)
        self.item = next(it for it in self.catalog.items
                         if it.occupied_cells == 1 and self.catalog.item_weight(it) > 0)

    def board(self, count):
        return MatchState(round_num=5, board_items=[
            BoardItem(r0=n//12, r1=n//12, c0=n%12, c1=n%12, exact_item_id=self.item.item_id)
            for n in range(count)])

    def test_reference_rejects_every_nonempty_tail(self):
        state = self.board(93)
        state.clues.ref_min = 93 * self.item.value
        state.clues.ref_max = state.clues.ref_min + 100
        result = self.predictor.predict(state, n_sim=100)
        self.assertTrue(result.visible_box_estimate)
        self.assertIsNone(result.extra_items_iqr)
        self.assertEqual(result.expected_total, state.clues.ref_min)

    def test_impossible_count_cannot_publish(self):
        state = self.board(118)
        state.clues.total_items = 121
        with self.assertRaises(NoRankSamples):
            self.predictor.predict(state, n_sim=100)

    def test_zero_prior_observed_category(self):
        item = self.catalog.by_id[412011306]
        state = MatchState(round_num=5, board_items=[
            BoardItem(r0=0, c0=0, r1=item.rows-1, c1=item.cols-1, exact_item_id=item.item_id)])
        state.clues.total_items = 1
        state.clues.by_category[item.category_id] = StatRow(avg_value=item.value)
        self.assertEqual(self.predictor.predict(state, n_sim=100).expected_total, item.value)
        state.clues.by_quality[1] = StatRow(count=0, avg_value=0)
        self.assertEqual(self.predictor.predict(state, n_sim=100).expected_total, item.value)

    def test_broken_index_keeps_state_available(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
                server.samples, "SAMPLES_DIR", Path(directory)):
            index = Path(directory) / server.samples.INDEX_NAME
            index.write_text("{}", encoding="utf8")
            state = server.get_state()
            self.assertIn("state", state)
            self.assertTrue(state["meta"]["sample_error"])
            self.assertEqual(index.read_text(), "{}")

    def test_rank_text_can_arrive_after_its_outline(self):
        parser = Mock()
        tracker = MatchStateTracker(parser)
        parser.detect_screen_and_header.return_value = ("board", 3, "个人选购", None, None)
        rect = BoardItem(r0=0, c0=1, r1=1, c1=1)
        parser.parse_board.side_effect = [[], [rect], [rect]]
        slot = (800, 160, 1100, 200)
        parser.checked_card_text_regions.side_effect = [[], [slot], [slot]]
        parser.reveal_events = []
        event = dict(condition="最高价值", count=1, attributes=["轮廓"], text="最高价值藏品的轮廓")
        with patch.object(tracker, "_frame_changed", side_effect=[True, True, False]):
            tracker.update(None)
            tracker.update(None)
            parser.parse_clue_texts.side_effect = lambda *args: parser.reveal_events.append(event)
            tracker.update(None)
        self.assertEqual([(r.kind, r.rect) for r in tracker.state.clues.rank_reveals],
                         [("value", (0, 1, 1, 1))])
