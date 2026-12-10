import unittest
from auction_predictor.cell_extent import infer_cells
from auction_predictor.estimate import clue_fields, load_model


class CellExtentTest(unittest.TestCase):
    def extent(self, texts, seen=(0,1,109)):
        return infer_cells({"B":len(seen)}, seen, [], [clue_fields(t) for t in texts], load_model())

    def test_rounded_mean_and_late_visible_cell(self):
        result = self.extent(["所有藏品占格每格的均价为73,188.17"])
        self.assertEqual((result["total"], result["confidence"]), (93, "高"))
        self.assertEqual(len(result["footprint"]), 93)
        self.assertIn(109, result["footprint"])

    def test_explicit_conflict_and_group_scope(self):
        self.assertIsNone(self.extent(["所有藏品的总占格数为2格"])["total"])
        self.assertEqual(self.extent(["所有藏品的总占格数为12格"])["total"], 12)
        partial = self.extent(["所有Z级藏品的总占格数为6格"])
        self.assertEqual((partial["low"], partial["confidence"]), (9, "低"))
        ambiguous = self.extent(["所有藏品占格每格的均价为100"])
        self.assertGreater(ambiguous["candidate_count"], 1)
        self.assertNotEqual(ambiguous["confidence"], "高")

    def test_unseen_board(self):
        self.assertIsNone(infer_cells({}, [], [], [], load_model()))
