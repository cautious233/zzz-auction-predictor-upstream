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

    def test_venue_switch_clears_old_quote_through_api(self):
        for mode in ("upstream", "community"):
            with self.subTest(mode=mode):
                engine = server.AppEngine()
                engine.forecast_mode = mode
                engine.tracker.state.in_auction = True
                old_venue = engine.catalog.venue
                new_venue = next(v for v in server.VENUE_PROFILES if v != old_venue)
                old = engine.predictor.predict(engine.tracker.state, n_sim=3).model_copy(
                    update={"simulations": server.MIN_PUBLISH_SIMULATIONS}
                )
                new = old.model_copy(update={"expected_total": old.expected_total + 1})
                predictor = engine.community_predictor if mode == "community" else engine.predictor
                during_switch = []

                def predict(state, *, n_sim):
                    if engine.catalog.venue == old_venue:
                        return old
                    during_switch.append(server.get_state())
                    if state.clues.total_items is not None:
                        return new
                    if mode == "community":
                        raise server.NoRankSamples("no ranked samples")
                    return new.model_copy(update={"simulations": server.MIN_PUBLISH_SIMULATIONS - 1})

                with (patch.object(server, "engine", engine),
                      patch.object(predictor, "predict", side_effect=predict) as mock_predict):
                    engine.recompute()
                    before = server.get_state()
                    self.assertEqual(before["prediction"]["expected_total"], old.expected_total)
                    same = server.set_venue(server.VenueReq(venue=old_venue))
                    self.assertEqual(same["prediction_revision"], before["prediction_revision"])
                    after = server.set_venue(server.VenueReq(venue=new_venue))
                    self.assertEqual(after["meta"]["venue"], new_venue)
                    self.assertEqual(after["meta"]["forecast_mode"], mode)
                    self.assertIsNone(after["prediction"])
                    self.assertGreater(after["prediction_revision"], before["prediction_revision"])
                    self.assertEqual(during_switch[0]["meta"]["venue"], new_venue)
                    self.assertIsNone(during_switch[0]["prediction"])
                    engine.recompute()
                    self.assertEqual(mock_predict.call_count, 2)
                    self.assertIsNone(server.get_state()["prediction"])
                    engine.tracker.state.clues.total_items = 4
                    engine.recompute()
                    recovered = server.get_state()
                    self.assertEqual(recovered["meta"]["venue"], new_venue)
                    self.assertEqual(recovered["prediction"]["expected_total"], new.expected_total)
