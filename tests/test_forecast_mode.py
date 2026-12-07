import unittest
from unittest.mock import patch

from fastapi import HTTPException

from zzz_auction import server


class ForecastModeTests(unittest.TestCase):
    def test_keeps_upstream_default_and_switches_without_old_forecast(self):
        engine = server.AppEngine()
        state = engine.tracker.state
        state.in_auction = True
        old = engine.predictor.predict(state, n_sim=3).model_copy(update={"simulations": 1500})
        new = old.model_copy(update={"expected_total": old.expected_total + 1})
        with (patch.object(server, "engine", engine),
              patch.object(engine.predictor, "predict", return_value=old) as upstream,
              patch.object(engine.community_predictor, "predict", return_value=new) as community):
            self.assertEqual(server.get_state()["meta"]["forecast_mode"], "upstream")
            engine.recompute()
            upstream.assert_called_once()
            response = server.set_forecast_mode(server.ForecastModeReq(mode="community"))
            community.assert_called_once()
            self.assertEqual(response["prediction"]["expected_total"], new.expected_total)
            response = server.set_forecast_mode(server.ForecastModeReq(mode="upstream"))
            self.assertEqual(upstream.call_count, 2)
            self.assertEqual(response["prediction"]["expected_total"], old.expected_total)
            with self.assertRaises(HTTPException) as error:
                server.set_forecast_mode(server.ForecastModeReq(mode="unknown"))
            self.assertEqual(error.exception.status_code, 400)
