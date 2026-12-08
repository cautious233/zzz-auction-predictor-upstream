import unittest
from unittest.mock import patch

from zzz_auction import server


class HeroForecastTests(unittest.TestCase):
    def test_only_new_skill_evidence_reruns_the_forecast(self):
        engine = server.AppEngine()
        state = engine.tracker.state
        state.in_auction = True
        state.round_num = 1
        engine.hero_skill_id = "miyabi"
        with patch.object(engine.predictor, "predict", wraps=engine.predictor.predict) as predict:
            engine.recompute()
            self.assertEqual(predict.call_args.args[0].clues.exhausted_qualities, [1])
            engine.recompute()
            self.assertEqual(predict.call_count, 1)
            state.round_num = 2
            engine.recompute()
            self.assertEqual(predict.call_count, 2)
            self.assertEqual(predict.call_args.args[0].clues.exhausted_qualities, [1, 2])
            self.assertEqual(state.clues.exhausted_qualities, [])
            engine.hero_skill_id = None
            engine.recompute()
            self.assertEqual(predict.call_args.args[0].clues.exhausted_qualities, [])
