import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from zzz_auction import server


class HudClueTests(unittest.TestCase):
    def test_clues_are_visible_with_previous_distribution_during_prediction(self):
        engine = server.AppEngine()
        state = engine.tracker.state
        state.in_auction = True
        state.screen_type = "clue_log"
        engine._forecast_match = state
        old = engine.predictor.predict(state, n_sim=1).model_copy(
            update={"expected_total": 1000, "simulations": 1500})
        new = old.model_copy(update={"expected_total": 2000})
        engine._publish_snapshot(state, old)
        revision = engine.clue_revision
        started = threading.Event()
        release = threading.Event()

        def recognize(_):
            state.clues.raw_texts.append("显示所有B级藏品的轮廓")
            return state

        def simulate(*args, **kwargs):
            started.set()
            release.wait(5)
            return new

        with (patch.object(server, "engine", engine),
              patch.object(engine.tracker, "update", side_effect=recognize),
              patch.object(engine.settlements, "observe", return_value=(False, None)),
              patch.object(engine.predictor, "predict", side_effect=simulate),
              patch.object(server, "record"),
              ThreadPoolExecutor(max_workers=1) as pool):
            future = pool.submit(engine._on_frame, None)
            try:
                self.assertTrue(started.wait(3))
                update = server.wait_for_clues(str(revision))
                snapshot = server.get_state()
                self.assertEqual(update["clues"]["raw_texts"], ["显示所有B级藏品的轮廓"])
                self.assertEqual(snapshot["prediction"]["expected_total"], 1000)
                self.assertEqual(snapshot["prediction_revision"], 1)
            finally:
                release.set()
            future.result(timeout=5)
            self.assertEqual(server.get_state()["prediction"]["expected_total"], 2000)
