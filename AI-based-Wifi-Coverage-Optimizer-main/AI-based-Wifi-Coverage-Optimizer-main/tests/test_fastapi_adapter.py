from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

if importlib.util.find_spec("fastapi") is None or importlib.util.find_spec("httpx2") is None:
    raise unittest.SkipTest("FastAPI/httpx2 are optional; install requirements-api.txt to run adapter tests")

from fastapi.testclient import TestClient
import api.fastapi_app as fastapi_app
from core.presets import load_preset
from services.service import MAX_REQUEST_BYTES, WifiTwinService


class FastAPIAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        # Swap the module-level service so the test never touches persistent user data.
        self.original_service = fastapi_app.service
        fastapi_app.service = WifiTwinService(layouts_dir=Path(self.temp.name) / "layouts")
        self.client = TestClient(fastapi_app.app)

    def tearDown(self):
        fastapi_app.service = self.original_service
        self.temp.cleanup()

    def test_docs_health_and_catalog(self):
        self.assertEqual(self.client.get("/api/health").status_code, 200)
        self.assertEqual(self.client.get("/openapi.json").status_code, 200)
        self.assertEqual(self.client.get("/docs").status_code, 200)
        self.assertEqual(self.client.get("/api/materials").status_code, 200)
        self.assertEqual(self.client.get("/api/presets").status_code, 200)

    def test_predict_and_crud(self):
        layout = load_preset("studio").to_dict()
        layout["layout_id"] = "fastapi-layout"
        response = self.client.post("/api/predict", json={"layout": layout, "cell_size_m": 0.5})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["layers"]["best_server_rssi_dbm"]["dtype"], "float16")
        self.assertEqual(self.client.post("/api/layouts", json=layout).status_code, 201)
        self.assertEqual(self.client.get("/api/layouts/fastapi-layout").status_code, 200)
        self.assertEqual(self.client.delete("/api/layouts/fastapi-layout").status_code, 200)

    def test_typed_validation_cors_and_size_limit(self):
        response = self.client.post("/api/predict", json={"engine": "invalid"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"], "request_validation_error")
        missing_layout = self.client.post("/api/predict", json={"engine": "physics"})
        self.assertEqual(missing_layout.status_code, 422)
        self.assertEqual(missing_layout.json()["error"], "request_validation_error")
        cors = self.client.options("/api/predict", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
        self.assertIn(cors.status_code, (200, 204))
        oversized = self.client.post("/api/predict", content=b"x" * (MAX_REQUEST_BYTES + 1), headers={"Content-Type": "application/json"})
        self.assertEqual(oversized.status_code, 413)
        self.assertEqual(oversized.json()["error"], "request_too_large")


    def test_site_report_returns_pdf(self):
        layout = load_preset("studio").to_dict()
        response = self.client.post("/api/site-report", json={"layout": layout, "engine": "physics", "cell_size_m": 0.75})
        self.assertEqual(response.status_code, 200, response.text[:300])
        self.assertTrue(response.content.startswith(b"%PDF-"))
        self.assertIn("application/pdf", response.headers.get("content-type", ""))
        self.assertIn("attachment", response.headers.get("content-disposition", ""))

    def test_optimizer_json_and_stream_routes(self):
        layout = load_preset("studio").to_dict()
        payload = {"layout": layout, "router_count": 1, "time_budget_s": 0.25,
                   "physics_cell_size_m": 0.75, "seed": 31}
        response = self.client.post("/api/optimize", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["physics_verified"])
        self.assertEqual(response.json()["seed"], 31)
        streamed = self.client.post("/api/optimize/stream", json=payload)
        self.assertEqual(streamed.status_code, 200, streamed.text)
        self.assertIn("text/event-stream", streamed.headers.get("content-type", ""))
        self.assertIn("event: progress", streamed.text)
        self.assertIn("event: result", streamed.text)
        self.assertIn('"physics_verified":true', streamed.text)


if __name__ == "__main__":
    unittest.main()
