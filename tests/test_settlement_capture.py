import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from zzz_auction import settlement_capture as sc
from zzz_auction.models import BoardItem


def _items(specs):
    """specs: [(cells, quality, has_outline)] -> BoardItem 列表"""
    out = []
    r = c = 0
    for cells, quality, outline in specs:
        out.append(BoardItem(r0=0, c0=0, r1=0, c1=cells - 1,
                             quality=quality, has_outline=outline))
    return out


class BoardRevealTests(unittest.TestCase):
    def test_fully_revealed_passes(self):
        items = _items([(1, 1, True)] * 40 + [(4, 3, True)] * 15)  # 100 格
        self.assertTrue(sc.board_fully_revealed(items))
        self.assertEqual(sc.board_cell_count(items), 100)

    def test_dashed_item_rejects(self):
        items = _items([(1, 1, True)] * 100 + [(1, 2, False)])  # 一条虚线
        self.assertFalse(sc.board_fully_revealed(items))

    def test_unknown_quality_rejects(self):
        items = _items([(1, 1, True)] * 100 + [(2, None, True)])  # 一个灰框
        self.assertFalse(sc.board_fully_revealed(items))

    def test_too_few_cells_rejects(self):
        items = _items([(1, 1, True)] * 50)  # 只有 50 格，不可能
        self.assertFalse(sc.board_fully_revealed(items))

    def test_empty_rejects(self):
        self.assertFalse(sc.board_fully_revealed([]))


class SaveSampleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.patch = mock.patch.object(sc, "SAMPLES_DIR", self.tmp)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_save_creates_png_and_index(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        stats = {"ok": True, "cells": 100, "unknown": 3,
                 "qualities": {1: 20, 3: 40, 4: 37}}
        rec = sc.save_sample(frame, "fuhao", "富豪场", stats, 7_805_060,
                             {"predicted_total": 8_264_305})

        self.assertTrue(rec["file"].startswith("fuhao_"))
        self.assertIn("7805060", rec["file"])          # 文件名带结算值
        self.assertTrue(rec["file"].endswith(".png"))
        self.assertTrue((self.tmp / rec["file"]).exists())

        index = json.loads((self.tmp / sc.INDEX_NAME).read_text(encoding="utf-8"))
        self.assertEqual(len(index["samples"]), 1)
        s = index["samples"][0]
        self.assertEqual(s["venue"], "fuhao")
        self.assertEqual(s["settlement_value"], 7_805_060)
        self.assertEqual(s["board_cells"], 100)
        self.assertEqual(s["unknown_cells"], 3)
        self.assertEqual(s["predicted_total"], 8_264_305)
        self.assertEqual(s["qualities"], {"1": 20, "3": 40, "4": 37})

    def test_multiple_saves_append(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        stats = {"ok": True, "cells": 100, "unknown": 0, "qualities": {2: 100}}
        for venue, val in (("fuhao", 1000), ("xingui", 2000)):
            sc.save_sample(frame, venue, venue, stats, val)
        samples = sc.list_samples()
        self.assertEqual(len(samples), 2)
        self.assertEqual({s["venue"] for s in samples}, {"fuhao", "xingui"})

    def test_unknown_value_still_saves(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        stats = {"ok": True, "cells": 100, "unknown": 0, "qualities": {1: 100}}
        rec = sc.save_sample(frame, "dazhong", "大众场", stats, None)
        self.assertIn("unknown", rec["file"])


class AnalyzeBoardTests(unittest.TestCase):
    def test_returns_reason_when_no_debrief(self):
        class P:
            def _classify_cell_color(self, hsv, r, c):
                return "empty", None

        # 全黑图找不到黄色 DEBRIEF 标签，应返回 ok=False 并说明原因
        r = sc.analyze_settlement_board(P(), np.zeros((720, 1280, 3), np.uint8))
        self.assertFalse(r["ok"])
        self.assertIn("DEBRIEF", r["reason"])


class ExtractValueTests(unittest.TestCase):
    """金额区布局：标签行 y<320，数值行 y>=320，两列以 x=418 为界。"""

    def _parser(self, entries):
        class FakeParser:
            def _ocr_roi(self, frame, *roi):
                return entries
        return FakeParser()

    def test_reads_both_columns(self):
        entries = [
            (346, 309, "盲盒价值", 0.95), (490, 310, "获拍者花费", 0.95),
            (345, 334, "6,641,250", 0.95), (490, 332, "7,220,000", 0.95),
        ]
        r = sc.extract_settlement_amounts(self._parser(entries), np.zeros((720, 1280, 3), np.uint8))
        self.assertEqual(r["value"], 6_641_250)
        self.assertEqual(r["paid"], 7_220_000)
        self.assertEqual(r["reason"], "")

    def test_rejects_stuck_numbers(self):
        # 两列被 OCR 拼成一串（issue #7 的原始症状）
        entries = [
            (346, 309, "盲盒价值", 0.95), (490, 310, "获拍者花费", 0.95),
            (400, 334, "6,641,250 7,220,000", 0.95),
        ]
        r = sc.extract_settlement_amounts(self._parser(entries), np.zeros((720, 1280, 3), np.uint8))
        self.assertIsNone(r["value"])
        self.assertIn("拼成一串", r["reason"])

    def test_missing_label_gives_reason(self):
        entries = [(345, 334, "6,641,250", 0.95)]
        r = sc.extract_settlement_amounts(self._parser(entries), np.zeros((720, 1280, 3), np.uint8))
        self.assertIsNone(r["value"])
        self.assertIn("盲盒价值", r["reason"])

    def test_low_confidence_dropped(self):
        entries = [
            (346, 309, "盲盒价值", 0.95), (490, 310, "获拍者花费", 0.95),
            (345, 334, "6,641,250", 0.4), (490, 332, "7,220,000", 0.95),
        ]
        r = sc.extract_settlement_amounts(self._parser(entries), np.zeros((720, 1280, 3), np.uint8))
        self.assertIsNone(r["value"])
        self.assertEqual(r["paid"], 7_220_000)

    def test_negative_profit_parsed(self):
        from zzz_auction.settlement_capture import _parse_amount
        self.assertEqual(_parse_amount("-578,750"), -578_750)
        self.assertEqual(_parse_amount("\u2212578,750"), -578_750)


if __name__ == "__main__":
    unittest.main()
