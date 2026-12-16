from __future__ import annotations

import base64
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.presets import load_preset
from services.service import ServiceError, WifiTwinService, encode_grid


class ServiceLayerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.service = WifiTwinService(layouts_dir=Path(self.temp.name) / "layouts", cache_size=4)
        self.layout = load_preset("studio").to_dict()
        self.layout["layout_id"] = "service-studio"

    def tearDown(self):
        self.temp.cleanup()

    def test_validate_materials_presets(self):
        result = self.service.validate(self.layout)
        self.assertTrue(result["valid"])
        self.assertIn("materials", self.service.materials())
        self.assertIn("2bhk", [p["name"] for p in self.service.presets()["presets"]])
        with self.assertRaises(ServiceError) as caught:
            self.service.validate({"schema_version": 1})
        self.assertEqual(caught.exception.status_code, 422)

    def test_layout_crud_persists_and_checks_safe_ids(self):
        saved = self.service.save_layout(self.layout, create_only=True)
        self.assertEqual(saved["layout_id"], "service-studio")
        self.assertEqual(self.service.load_layout("service-studio")["name"], self.layout["name"])
        listed = self.service.list_layouts()
        self.assertEqual(listed["count"], 1)
        update = dict(self.layout, name="Updated studio")
        self.service.save_layout(update, layout_id="service-studio")
        self.assertEqual(self.service.load_layout("service-studio")["name"], "Updated studio")
        with self.assertRaises(ServiceError) as unsafe:
            self.service.load_layout("../escape")
        self.assertEqual(unsafe.exception.status_code, 422)
        self.assertEqual(self.service.delete_layout("service-studio")["deleted"], True)
        with self.assertRaises(ServiceError):
            self.service.load_layout("service-studio")

    def test_prediction_grids_are_encoded_float16_and_png_optional(self):
        request = {"layout": self.layout, "engine": "physics", "cell_size_m": 0.5, "include_png": True}
        response = self.service.predict(request)
        self.assertIn("best_server_rssi_dbm", response["layers"])
        self.assertIn("best_server_index", response["layers"])
        self.assertEqual(response["layers"]["best_server_index"]["dtype"], "int16")
        self.assertEqual(response["layers"]["best_server_index"]["shape"], response["grid"]["shape"])
        self.assertEqual(response["layers"]["best_server_rssi_dbm"]["dtype"], "float16")
        grid = response["layers"]["best_server_rssi_dbm"]
        arr = np.frombuffer(base64.b64decode(grid["data"]), dtype="<f2").reshape(grid["shape"])
        self.assertEqual(list(arr.shape), response["grid"]["shape"])
        self.assertTrue(np.isfinite(arr).all())
        png = response["heatmap_png"]
        self.assertEqual(base64.b64decode(png["data"])[:8], b"\x89PNG\r\n\x1a\n")
        self.assertIn("health_score", response["metrics"])
        self.assertEqual(response["cache"], "miss")
        second = self.service.predict(request)
        self.assertEqual(second["cache"], "hit")
        self.assertEqual(second["grid"], response["grid"])

    def test_request_errors_are_framework_independent(self):
        for request, code in [({"engine": "magic", "layout": self.layout}, "invalid_engine"),
                              ({"engine": "physics", "layout": self.layout, "cell_size_m": 0.001}, "invalid_cell_size"),
                              ({"engine": "physics"}, "missing_layout")]:
            with self.subTest(code=code), self.assertRaises(ServiceError) as caught:
                self.service.predict(request)
            self.assertEqual(caught.exception.code, code)

    def test_ai_engine_falls_back_if_model_is_missing(self):
        response = self.service.predict({"layout": self.layout, "engine": "ai", "model_path": str(Path(self.temp.name) / "missing.onnx")})
        self.assertEqual(response["engine_requested"], "ai")
        self.assertEqual(response["engine_used"], "physics_fallback")
        self.assertTrue(response["fallback_reasons"])

    def test_saved_global_calibration_parameters_are_applied_to_physics(self):
        baseline = self.service.predict({"layout": self.layout, "engine": "physics", "cell_size_m": 0.5})
        calibrated_layout = json.loads(json.dumps(self.layout))
        calibrated_layout.setdefault("metadata", {})["calibration"] = {
            "parameters": {
                "path_loss_exponent": 2.0,
                "material_loss_scale": 1.0,
                "tx_offset_db": 6.0,
            }
        }
        calibrated = self.service.predict({"layout": calibrated_layout, "engine": "physics", "cell_size_m": 0.5})
        self.assertAlmostEqual(
            calibrated["metrics"]["median_rssi_dbm"] - baseline["metrics"]["median_rssi_dbm"],
            6.0,
            places=4,
        )

    def test_invalid_saved_calibration_parameters_are_rejected(self):
        bad_layout = json.loads(json.dumps(self.layout))
        bad_layout.setdefault("metadata", {})["calibration"] = {
            "parameters": {"path_loss_exponent": 100.0, "material_loss_scale": 1.0, "tx_offset_db": 0.0}
        }
        with self.assertRaises(ServiceError) as caught:
            self.service.predict({"layout": bad_layout, "engine": "physics", "cell_size_m": 0.5})
        self.assertEqual(caught.exception.code, "calibration_parameters_invalid")

    def test_saved_layout_mutation_invalidates_cached_predictions(self):
        self.service.save_layout(self.layout, create_only=True)
        request = {"layout_id": "service-studio", "engine": "physics", "cell_size_m": 0.5}
        first = self.service.predict(request)
        second = self.service.predict(request)
        self.assertEqual(first["cache"], "miss")
        self.assertEqual(second["cache"], "hit")
        changed = json.loads(json.dumps(self.layout))
        changed["routers"][0]["tx_power_dbm"] -= 6
        self.service.save_layout(changed, layout_id="service-studio")
        third = self.service.predict(request)
        self.assertEqual(third["cache"], "miss")
        self.assertLess(third["metrics"]["median_rssi_dbm"], first["metrics"]["median_rssi_dbm"])

    def test_inflight_prediction_cannot_poison_cache_after_layout_save(self):
        self.service.save_layout(self.layout, create_only=True)
        request = {"layout_id": "service-studio", "engine": "physics", "cell_size_m": 0.5}
        loaded_old_layout = threading.Event()
        release_old_prediction = threading.Event()
        first_call_lock = threading.Lock()
        should_pause = {"value": True}
        original_resolver = self.service._resolve_prediction_layout
        old_result = {}
        thread_errors = []

        def delayed_resolver(req):
            resolved = original_resolver(req)
            with first_call_lock:
                pause_this_call = should_pause["value"]
                should_pause["value"] = False
            if pause_this_call:
                loaded_old_layout.set()
                if not release_old_prediction.wait(timeout=10):
                    raise TimeoutError("Test timed out waiting to release old prediction")
            return resolved

        def run_old_prediction():
            try:
                old_result.update(self.service.predict(request))
            except Exception as exc:  # make thread failures visible to unittest
                thread_errors.append(exc)

        with patch.object(self.service, "_resolve_prediction_layout", side_effect=delayed_resolver):
            worker = threading.Thread(target=run_old_prediction)
            worker.start()
            self.assertTrue(loaded_old_layout.wait(timeout=10), "old prediction did not reach synchronization point")
            changed = json.loads(json.dumps(self.layout))
            changed["routers"][0]["tx_power_dbm"] -= 6
            self.service.save_layout(changed, layout_id="service-studio")
            release_old_prediction.set()
            worker.join(timeout=15)

        self.assertFalse(worker.is_alive(), "prediction worker did not finish")
        self.assertEqual(thread_errors, [])
        self.assertEqual(old_result.get("cache"), "miss")
        current = self.service.predict(request)
        self.assertEqual(current["cache"], "miss")
        self.assertLess(current["metrics"]["median_rssi_dbm"], old_result["metrics"]["median_rssi_dbm"])

    def test_encode_grid_shape_dtype(self):
        array = np.asarray([[1.25, -2.5]], dtype=np.float32)
        encoded = encode_grid(array)
        decoded = np.frombuffer(base64.b64decode(encoded["data"]), dtype="<f2").reshape(encoded["shape"])
        self.assertEqual(decoded.dtype, np.dtype("float16"))
        np.testing.assert_allclose(decoded, array, atol=0.001)


if __name__ == "__main__":
    unittest.main()

class CalibrationServiceTests(unittest.TestCase):
    def test_calibration_endpoint_service_payload(self):
        from services.service import WifiTwinService
        from core.presets import load_preset
        import numpy as np
        layout=load_preset('studio').to_dict()
        rows=[]
        for i,d in enumerate([1.2,1.8,2.5,3.4,4.2,5.5]):
            rows.append({'x':float(i),'y':1.0,'distance_m':d,'band_ghz':2.4,'tx_power_dbm':20.,'wall_loss_db':float(i%2)*2,'rssi_dbm':-40-10*2.5*np.log10(d)-float(i%2)*2+1})
        result=WifiTwinService(layouts_dir=tempfile.mkdtemp()).calibrate({'layout':layout,'measurements':rows})
        self.assertIn('parameters',result); self.assertIn('loo_rmse_db',result); self.assertIn('residual_kriging',result['calibration'])

    def test_manual_survey_rows_get_distance_and_wall_loss_from_layout(self):
        from core.presets import load_preset
        from services.service import WifiTwinService
        layout = load_preset("studio").to_dict()
        router = layout["routers"][0]
        measurements = [
            {
                "x": router["x"] + distance,
                "y": router["y"] + 0.4,
                "rssi_dbm": -60.0 + index,
                "router_id": router["id"],
                # These deliberately incorrect values must be replaced by the
                # selected router and actual layout geometry.
                "tx_power_dbm": 1.0,
                "band_ghz": 5.0 if router["band_ghz"] == 2.4 else 2.4,
                "distance_m": 1000.0,
                "wall_loss_db": 999.0,
            }
            for index, distance in enumerate((1.2, 2.0, 3.2))
        ]
        captured = {}

        def fake_calibrate_layout(layout_value, normalized):
            captured["measurements"] = normalized
            return {
                "layout": {**layout_value, "metadata": {"calibration": {}}},
                "parameters": {},
                "sample_count": len(normalized),
                "rmse_before_db": 0.0,
                "rmse_after_db": 0.0,
                "loo_rmse_db": None,
            }

        with patch("core.calibration.calibrate_layout", side_effect=fake_calibrate_layout):
            WifiTwinService(layouts_dir=tempfile.mkdtemp()).calibrate(
                {"layout": layout, "measurements": measurements}
            )

        normalized = captured["measurements"]
        self.assertEqual(len(normalized), 3)
        for raw, row in zip(measurements, normalized):
            expected_distance = np.hypot(raw["x"] - router["x"], raw["y"] - router["y"])
            self.assertAlmostEqual(row["distance_m"], max(0.5, float(expected_distance)))
            self.assertEqual(row["tx_power_dbm"], router["tx_power_dbm"])
            self.assertEqual(row["antenna_gain_dbi"], router["antenna_gain_dbi"])
            self.assertEqual(row["band_ghz"], router["band_ghz"])
            self.assertNotEqual(row["wall_loss_db"], 999.0)
