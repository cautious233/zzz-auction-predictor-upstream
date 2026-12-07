import threading
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from zzz_auction.capture import ScreenCaptureWorker


class CaptureTests(unittest.TestCase):
    def test_restart_waits_for_in_flight_frame(self):
        first_frame = threading.Event()
        release_frame = threading.Event()
        second_frame = threading.Event()
        owners = []
        screen = SimpleNamespace(monitors=[None, {}], grab=lambda _: np.zeros((1, 1, 4), np.uint8))

        def receive(_, captured):
            owners.append(threading.current_thread())
            if len(owners) == 1:
                first_frame.set()
                release_frame.wait(5)
            else:
                second_frame.set()

        worker = ScreenCaptureWorker(receive, interval_sec=60)
        with patch("zzz_auction.capture.mss.mss", side_effect=lambda: nullcontext(screen)):
            worker.start()
            try:
                self.assertTrue(first_frame.wait(3))
                worker.stop()
                self.assertFalse(worker.running)
                restarting = threading.Thread(target=worker.start)
                restarting.start()
                try:
                    self.assertFalse(second_frame.wait(0.1))
                finally:
                    release_frame.set()
                    restarting.join(3)
                self.assertTrue(second_frame.wait(3))
                self.assertFalse(owners[0].is_alive())
                self.assertIsNot(owners[0], owners[1])
            finally:
                release_frame.set()
                worker.stop()
                worker._thread.join(3)
            self.assertFalse(worker._thread.is_alive())
