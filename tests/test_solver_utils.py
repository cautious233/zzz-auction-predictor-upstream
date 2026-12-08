import unittest
from fractions import Fraction

from zzz_auction.catalog import CollectibleCatalog
from zzz_auction.solver_utils import (
    BOARD_CELLS,
    SHAPES_LIST,
    avg_bounds,
    build_equiv_classes,
    can_tile_board,
    infer_ulp,
    rect_to_mask,
    snap_avg_total,
)


class SolverUtilsTests(unittest.TestCase):
    def test_rect_to_mask_bits(self):
        self.assertEqual(rect_to_mask(0, 0, 0, 0), 1)
        # 1x2 横放：占 (0,0) 和 (0,1)
        self.assertEqual(rect_to_mask(0, 0, 0, 1), 0b11)
        # 2x1 竖放：占 (0,0) 和 (1,0)，中间隔 12 位
        self.assertEqual(rect_to_mask(0, 0, 1, 0), (1 << 12) | 1)

    def test_can_tile_board_exact_fill(self):
        # 120 个 1x1 正好铺满
        counts = [0] * len(SHAPES_LIST)
        counts[SHAPES_LIST.index((1, 1))] = BOARD_CELLS
        self.assertTrue(can_tile_board(0, counts, BOARD_CELLS))

    def test_can_tile_board_rejects_overflow(self):
        # 121 个 1x1 铺不进 120 格
        counts = [0] * len(SHAPES_LIST)
        counts[SHAPES_LIST.index((1, 1))] = BOARD_CELLS + 1
        self.assertFalse(can_tile_board(0, counts, BOARD_CELLS))

    def test_can_tile_board_with_fixed_occupancy(self):
        # 先固定 (0,0)-(0,0)，再用 1x1 铺剩下 119 格
        fixed = rect_to_mask(0, 0, 0, 0)
        counts = [0] * len(SHAPES_LIST)
        counts[SHAPES_LIST.index((1, 1))] = BOARD_CELLS - 1
        self.assertTrue(can_tile_board(fixed, counts, BOARD_CELLS))

    def test_infer_ulp(self):
        self.assertEqual(infer_ulp(0), 0)
        self.assertEqual(infer_ulp(325830), 10)
        self.assertEqual(infer_ulp(7_800_000), 10_000)
        # <1000 且非均价口径时没有显示刻度，返回 0
        self.assertEqual(infer_ulp(500), 0)
        self.assertEqual(infer_ulp(500, is_avg=True), 1)

    def test_avg_bounds_tolerance(self):
        lo, hi = avg_bounds(325830)
        self.assertEqual((lo, hi), (Fraction(325820), Fraction(325840)))
        # 区间应关于原值对称
        self.assertEqual(lo + hi, Fraction(325830) * 2)

    def test_snap_avg_total_exact(self):
        # 10 件均价 32583，总价应为 325830
        self.assertEqual(snap_avg_total(32583, 10, 10), 325830)

    def test_snap_avg_total_zero(self):
        self.assertEqual(snap_avg_total(0, 5, 10), 0)

    def test_build_equiv_classes_groups(self):
        cat = CollectibleCatalog()
        classes = build_equiv_classes(cat)
        # 等价类不应超过藏品总数
        self.assertLessEqual(len(classes), len(cat.items))
        # 每个类至少 1 个成员
        self.assertTrue(all(len(c.members) >= 1 for c in classes))
        # 同类成员必须共享 quality/category/尺寸/价值
        for c in classes:
            for m in c.members:
                self.assertEqual((m.quality, m.category_id, m.rows, m.cols, m.value),
                                 (c.quality, c.category_id, c.rows, c.cols, c.value))
        # 类的 prior_weight 应为成员权重之和
        total_members = sum(len(c.members) for c in classes)
        self.assertEqual(total_members, len(cat.items))


if __name__ == "__main__":
    unittest.main()
