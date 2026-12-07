import unittest

import numpy as np

from zzz_auction.vision import BoardVisionParser


class BoardFadeTests(unittest.TestCase):
    def test_round_fade_is_rejected_even_when_the_frame_is_unobstructed(self):
        parser = BoardVisionParser.__new__(BoardVisionParser)
        board = np.zeros((720, 1280, 3), dtype=np.uint8)
        board[165:600, 723:730] = 118
        board[103:127, 320:510] = 255
        self.assertTrue(parser.is_board_complete(board))
        self.assertFalse(parser.is_board_complete((board * 0.44).astype(np.uint8)))
        self.assertTrue(parser.is_board_complete(board))
