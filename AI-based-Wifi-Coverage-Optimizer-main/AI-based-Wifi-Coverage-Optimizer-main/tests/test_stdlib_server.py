from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from api.server import make_server
from core.presets import load_preset
from services.service import MAX_REQUEST_BYTES, WifiTwinService


class StdlibServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        service = WifiTwinService(layouts_dir=Path(cls.temp.name) / "layouts")
        cls.server = make_server("127.0.0.1", 0, service)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)
        cls.temp.cleanup()

    def _request(self, path, method="GET", payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data is not None else {})
        try:
            with urllib.request.urlopen(req, timeout=10) as res:
                raw = res.read()
                return res.status, json.loads(raw) if raw else None, dict(res.headers)
        except urllib.error.HTTPError as exc:
            try:
                raw = exc.read()
                return exc.code, json.loads(raw) if raw else None, dict(exc.headers)
            finally:
                exc.close()

    def test_health_materials_and_presets_routes(self):
        status, health, headers = self._request("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(headers["Access-Control-Allow-Origin"], "*")
        self.assertIn("materials", self._request("/api/materials")[1])
        self.assertGreater(self._request("/api/presets")[1]["count"] if "count" in self._request("/api/presets")[1] else len(self._request("/api/presets")[1]["presets"]), 0)
        self.assertEqual(self._request("/api/presets/studio")[0], 200)

    def test_predict_and_layout_crud_routes(self):
        layout = load_preset("studio").to_dict()
        layout["layout_id"] = "stdlib-crud"
        status, prediction, _ = self._request("/api/predict", "POST", {"layout": layout, "cell_size_m": 0.5, "include_png": True})
        self.assertEqual(status, 200)
        self.assertEqual(prediction["layers"]["best_server_rssi_dbm"]["dtype"], "float16")
        self.assertIn("heatmap_png", prediction)
        self.assertEqual(self._request("/api/layouts", "POST", layout)[0], 201)
        self.assertEqual(self._request("/api/layouts/stdlib-crud")[0], 200)
        updated = dict(layout, name="Updated over HTTP")
        self.assertEqual(self._request("/api/layouts/stdlib-crud", "PUT", updated)[0], 200)
        self.assertEqual(self._request("/api/layouts/stdlib-crud")[1]["name"], "Updated over HTTP")
        self.assertEqual(self._request("/api/analyze", "POST", {"layout": layout, "cell_size_m": 0.5})[0], 200)
        self.assertEqual(self._request("/api/layouts/stdlib-crud", "DELETE")[0], 200)
        self.assertEqual(self._request("/api/layouts/stdlib-crud")[0], 404)

    def test_site_report_returns_pdf_attachment(self):
        layout = load_preset("studio").to_dict()
        request = urllib.request.Request(self.base + "/api/site-report", data=json.dumps({
            "layout": layout, "engine": "physics", "cell_size_m": 0.75
        }).encode("utf-8"), method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=15) as response:
            body = response.read()
            self.assertEqual(response.status, 200)
            self.assertTrue(body.startswith(b"%PDF-"))
            self.assertIn("application/pdf", response.headers.get("Content-Type", ""))
            self.assertIn("attachment", response.headers.get("Content-Disposition", ""))

    def test_invalid_json_and_oversize_request(self):
        req = urllib.request.Request(self.base + "/api/predict", data=b"not-json", method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=5)
            self.fail("Expected invalid JSON response")
        except urllib.error.HTTPError as exc:
            try:
                self.assertEqual(exc.code, 400)
                self.assertEqual(json.loads(exc.read())["error"], "invalid_json")
            finally:
                exc.close()
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=5)
        conn.putrequest("POST", "/api/predict")
        conn.putheader("Content-Length", str(MAX_REQUEST_BYTES + 1))
        conn.putheader("Content-Type", "application/json")
        conn.endheaders()
        response = conn.getresponse()
        self.assertEqual(response.status, 413)
        self.assertEqual(json.loads(response.read())["error"], "request_too_large")
        conn.close()


    def test_optimizer_json_and_sse_stream_routes(self):
        layout = load_preset("studio").to_dict()
        payload = {"layout": layout, "router_count": 1, "time_budget_s": 0.25,
                   "physics_cell_size_m": 0.75, "seed": 29}
        status, result, _ = self._request("/api/optimize", "POST", payload)
        self.assertEqual(status, 200)
        self.assertTrue(result["physics_verified"])
        self.assertEqual(result["seed"], 29)
        self.assertEqual(len(result["routers"]), 1)

        request = urllib.request.Request(
            self.base + "/api/optimize/stream", data=json.dumps(payload).encode("utf-8"),
            method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=15) as response:
            self.assertIn("text/event-stream", response.headers.get("Content-Type", ""))
            lines = []
            # SSE is intentionally keep-alive. Read through the terminal result
            # event rather than waiting for connection close.
            while True:
                line = response.readline().decode("utf-8")
                if not line:
                    break
                lines.append(line)
                if line.startswith("event: result") or line.startswith("event: error"):
                    # Read its data line and blank event separator.
                    lines.append(response.readline().decode("utf-8"))
                    lines.append(response.readline().decode("utf-8"))
                    break
            stream = "".join(lines)
        self.assertIn("event: progress", stream)
        self.assertIn("event: result", stream)
        self.assertIn('"physics_verified":true', stream)


if __name__ == "__main__":
    unittest.main()
