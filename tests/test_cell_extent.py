import unittest
from auction_predictor.cell_extent import feasible_counts, infer_cells
from auction_predictor.estimate import clue_fields, load_model, predict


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

    def test_projected_tiles_exclude_all_seen_positions(self):
        result = self.extent(["所有藏品的总占格数为12格"])
        self.assertEqual(set(result["projected"]), set(range(2, 10)))
        self.assertEqual(result["row_implied"], [108])
        self.assertIn(109, result["footprint"])

    def test_cell_average_price_uses_same_feasible_counts_as_board(self):
        clues = [clue_fields("所有藏品占格每格的均价为61,965.22")]
        colors = {"B": 41}
        counts, _, _ = feasible_counts(colors, (), clues)
        self.assertEqual(counts, {46, 69, 92, 115})
        model = load_model()
        calibrated = predict(None, colors, clues, model)
        self.assertEqual(calibrated.bid, 5700800)
        self.assertGreater(calibrated.upper, calibrated.bid)
        uniform = predict(None, colors, clues, {})
        self.assertGreaterEqual(uniform.bin_edges[0], 2850400)
        self.assertLess(uniform.mean, calibrated.mean)

    def test_tenth_row_ninth_cell(self):
        seen = (0, 99, 116)
        result = self.extent([], seen)
        self.assertGreaterEqual(result["total"], 117)
        self.assertTrue(set(range(108, 117)).issubset(result["footprint"]))
        self.assertEqual(set(result["row_implied"]), {96, 97, 98, *range(108, 116)})
        self.assertFalse(set(result["row_implied"]) & set(result["projected"]))
        self.assertIsNone(self.extent(["所有藏品的总占格数为8格"], seen)["total"])

    def test_unseen_board(self):
        self.assertIsNone(infer_cells({}, [], [], [], load_model()))

    def test_shallow_dense_boards_end_on_their_own_last_row(self):
        for frontier in (81, 96):
            with self.subTest(frontier=frontier):
                seen = [i for i in range(frontier) if i % 5 != 1]
                result = self.extent([], seen)
                self.assertEqual(result["total"], frontier)
                self.assertEqual(set(result["footprint"]), set(range(frontier)))
                self.assertGreater(result["high"], frontier)

    def test_early_revelation_does_not_end_the_board_at_row_one(self):
        result = self.extent([], range(12))
        self.assertGreater(result["total"], 24)

    def test_candidate_inside_measured_category_is_not_added_again(self):
        box = (0, 0, 1, 1, "Z")
        clues = [clue_fields("音像文件类藏品的总价值为3,500,000"),
                 clue_fields("音像文件类藏品的总数量为2件")]
        args = ((100000, 9000000), {"Z":4, "empty":116}, clues, load_model())
        covered = predict(*args, pieces=[box], item_prices={box:(1500000,3000000)},
                          item_categories={box:"音像文件"})
        baseline = predict(*args, pieces=[box])
        self.assertEqual(baseline.bid, covered.bid)
        independent = predict(*args, pieces=[box], item_prices={box:(1500000,3000000)},
                              item_categories={box:"战术装备"})
        self.assertGreater(independent.bid, covered.bid)
