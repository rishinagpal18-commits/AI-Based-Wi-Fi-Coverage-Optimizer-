"""Deployment tests: frontend served from the API process (Render), HEAD
support, static-file safety, PORT handling and the main API routes.

Uses raw ``http.client`` so redirects are not followed and HEAD bodies can be
checked byte-for-byte.
"""
from __future__ import annotations

import http.client
import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import api.server as server_module
from api.server import make_server, resolve_static_path
from core.config import load_config
from core.presets import load_preset
from services.service import WifiTwinService

ROOT = Path(__file__).resolve().parents[1]
PRESETS = sorted(p.stem for p in (ROOT / "examples" / "presets").glob("*.json"))


class DeploymentServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        service = WifiTwinService(layouts_dir=Path(cls.temp.name) / "layouts")
        cls.server = make_server("127.0.0.1", 0, service)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)
        cls.temp.cleanup()

    def request(self, method, path, payload=None, timeout=30):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if body is not None else {}
        # skip_host/accept_encoding keep the raw path (with "..") exactly as written.
        conn.putrequest(method, path, skip_accept_encoding=True)
        conn.putheader("Host", f"127.0.0.1:{self.port}")
        for key, value in headers.items():
            conn.putheader(key, value)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        response = conn.getresponse()
        data = response.read()
        result = (response.status, {k.lower(): v for k, v in response.getheaders()}, data)
        conn.close()
        return result

    # ---- frontend serving -------------------------------------------------
    def test_root_redirects_to_frontend(self):
        status, headers, _ = self.request("GET", "/")
        self.assertEqual(status, 302)
        self.assertEqual(headers["location"], "/web/")
        status, headers, _ = self.request("GET", "/web")
        self.assertEqual(status, 301)
        self.assertEqual(headers["location"], "/web/")

    def test_web_serves_the_real_editor(self):
        status, headers, body = self.request("GET", "/web/")
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "text/html; charset=utf-8")
        self.assertEqual(body, (ROOT / "web" / "index.html").read_bytes())
        self.assertIn(b'<script type="module" src="./js/app.js">', body)
        self.assertEqual(self.request("GET", "/web/index.html")[0], 200)

    def test_javascript_css_and_assets(self):
        for path, ctype in (("/web/js/app.js", "text/javascript; charset=utf-8"),
                            ("/web/js/api-config.js", "text/javascript; charset=utf-8"),
                            ("/web/styles.css", "text/css; charset=utf-8"),
                            ("/examples/assets/messy-house-reference.svg", "image/svg+xml")):
            with self.subTest(path=path):
                status, headers, body = self.request("GET", path)
                self.assertEqual(status, 200)
                self.assertEqual(headers["content-type"], ctype)
                self.assertEqual(int(headers["content-length"]), len(body))
                self.assertEqual(headers["x-content-type-options"], "nosniff")

    def test_every_preset_json_is_served(self):
        self.assertTrue(PRESETS)
        for name in PRESETS:
            with self.subTest(preset=name):
                # The editor fetches ../examples/presets/<name>.json from /web/.
                status, headers, body = self.request("GET", f"/examples/presets/{name}.json")
                self.assertEqual(status, 200)
                self.assertEqual(headers["content-type"], "application/json; charset=utf-8")
                self.assertIn("walls", json.loads(body))

    # ---- HEAD -------------------------------------------------------------
    def test_head_matches_get_without_body(self):
        for path in ("/", "/web/", "/web/js/app.js", "/api/health", "/web/styles.css",
                     "/examples/presets/studio.json", "/api/presets"):
            with self.subTest(path=path):
                get_status, get_headers, get_body = self.request("GET", path)
                head_status, head_headers, head_body = self.request("HEAD", path)
                self.assertEqual(head_status, get_status)
                self.assertEqual(head_body, b"")
                self.assertEqual(head_headers.get("content-type"), get_headers.get("content-type"))
                if path != "/api/health":  # health includes a live uptime value
                    self.assertEqual(head_headers["content-length"], str(len(get_body)))
        self.assertNotEqual(self.request("HEAD", "/")[0], 501)

    def test_head_on_missing_file_is_404_without_body(self):
        status, _, body = self.request("HEAD", "/web/missing.js")
        self.assertEqual(status, 404)
        self.assertEqual(body, b"")

    def test_options_lists_head(self):
        status, headers, _ = self.request("OPTIONS", "/api/predict")
        self.assertEqual(status, 204)
        self.assertIn("HEAD", headers["access-control-allow-methods"])

    # ---- safety -----------------------------------------------------------
    def test_missing_and_private_files_are_404(self):
        for path in ("/web/missing.js", "/web/js/", "/examples/presets/nope.json",
                     "/web/README.md", "/web/QA_CHECKLIST.md",
                     "/web/tests/playwright_editor_smoke.py", "/web/screenshots/step9_api_server.log",
                     "/web/.gitignore", "/examples/.hidden", "/config.json", "/core/config.py",
                     "/Dockerfile", "/requirements.txt"):
            with self.subTest(path=path):
                self.assertEqual(self.request("GET", path)[0], 404)

    def test_directory_traversal_is_blocked(self):
        secret = (ROOT / "config.json").read_bytes()
        for path in ("/web/../config.json", "/web/%2e%2e/config.json", "/web/..%2fconfig.json",
                     "/web/%2e%2e%2f%2e%2e%2fetc/passwd", "/examples/../core/config.py",
                     "/web/js/../../api/server.py", "/web/..%5cconfig.json", "/web/%00index.html",
                     "/examples/presets/..%2f..%2fconfig.json"):
            with self.subTest(path=path):
                status, _, body = self.request("GET", path)
                self.assertEqual(status, 404)
                self.assertNotIn(secret, body)
                self.assertNotIn(b"root:", body)

    def test_symlink_escaping_the_mount_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            mount = Path(tmp) / "web"
            mount.mkdir()
            (mount / "ok.js").write_text("1", encoding="utf-8")
            try:
                (mount / "leak.json").symlink_to(ROOT / "config.json")
            except (OSError, NotImplementedError):
                self.skipTest("symlinks not supported on this filesystem")
            with mock.patch.dict(server_module.STATIC_MOUNTS, {"/web/": mount}):
                self.assertEqual(resolve_static_path("/web/ok.js")[0], "file")
                self.assertEqual(resolve_static_path("/web/leak.json")[0], "not_found")

    # ---- API still works --------------------------------------------------
    def test_api_routes_still_work(self):
        layout = load_preset("studio").to_dict()
        status, _, body = self.request("POST", "/api/predict", {"layout": layout, "cell_size_m": 0.5, "include_png": False})
        self.assertEqual(status, 200)
        self.assertIn("layers", json.loads(body))

        status, _, body = self.request("POST", "/api/optimize", {"layout": layout, "router_count": 1,
                                                                   "time_budget_s": 0.5, "physics_cell_size_m": 0.75})
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["physics_verified"])

        router = layout["routers"][0]
        # Same fields the editor's survey panel sends.
        measurements = [{"x": router["x"] + dx, "y": router["y"] + dy, "rssi_dbm": rssi, "band_ghz": router["band_ghz"],
                         "tx_power_dbm": router["tx_power_dbm"], "distance_m": max(0.5, (dx * dx + dy * dy) ** 0.5),
                         "wall_loss_db": 0, "layout_id": "deploy-test", "source": "phone_csv"}
                        for dx, dy, rssi in ((0.5, 0.0, -38), (1.5, 0.5, -47), (2.5, 1.0, -53), (-1.0, 0.5, -45), (3.0, -0.5, -56))]
        status, _, body = self.request("POST", "/api/calibrate", {"layout": layout, "measurements": measurements, "save": False})
        self.assertEqual(status, 200, body[:300])
        self.assertIn("parameters", json.loads(body))

        status, headers, body = self.request("POST", "/api/site-report", {"layout": layout, "engine": "physics", "cell_size_m": 0.75})
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "application/pdf")
        self.assertTrue(body.startswith(b"%PDF"))

    def test_prediction_and_pdf_work_after_calibration(self):
        # Regression: applying the saved residual correction assigned to a
        # frozen dataclass, so every predict/site-report on a calibrated
        # layout returned HTTP 500 (FrozenInstanceError).
        layout = load_preset("2bhk").to_dict()
        rows = ((1.0, 1.0, -45), (3.0, 2.0, -52), (6.0, 3.0, -60), (8.0, 6.0, -66), (2.0, 6.0, -58))
        measurements = [{"x": x, "y": y, "rssi_dbm": r, "band_ghz": 5, "tx_power_dbm": 18, "distance_m": 1,
                         "wall_loss_db": 0, "layout_id": "deploy-test", "source": "phone_csv"} for x, y, r in rows]
        status, _, body = self.request("POST", "/api/calibrate", {"layout": layout, "measurements": measurements, "save": False})
        self.assertEqual(status, 200, body[:300])
        calibration = json.loads(body)["calibration"]
        self.assertIn("residual_kriging", calibration)
        layout.setdefault("metadata", {})["calibration"] = calibration  # what the editor stores
        status, _, body = self.request("POST", "/api/predict", {"layout": layout, "cell_size_m": 0.5, "engine": "physics"})
        self.assertEqual(status, 200, body[:300])
        self.assertIn("layers", json.loads(body))
        status, headers, body = self.request("POST", "/api/site-report", {"layout": layout, "engine": "physics", "cell_size_m": 0.75})
        self.assertEqual(status, 200, body[:300])
        self.assertTrue(body.startswith(b"%PDF"))

    def test_optimize_stream_still_streams(self):
        layout = load_preset("studio").to_dict()
        status, headers, body = self.request("POST", "/api/optimize/stream", {"layout": layout, "router_count": 1,
                                                                             "time_budget_s": 0.5, "physics_cell_size_m": 0.75})
        self.assertEqual(status, 200)
        self.assertTrue(headers["content-type"].startswith("text/event-stream"))
        self.assertIn(b"event: progress", body)
        self.assertIn(b"event: result", body)

    def test_post_to_static_path_is_not_served(self):
        self.assertEqual(self.request("POST", "/web/index.html", {"x": 1})[0], 404)


class PortConfigTests(unittest.TestCase):
    def _clean_env(self, **extra):
        env = {k: v for k, v in os.environ.items() if k not in ("PORT", "WIFITWIN_PORT", "WIFITWIN_HOST")}
        env.update(extra)
        return mock.patch.dict(os.environ, env, clear=True)

    def test_render_port_wins_and_binds_all_interfaces(self):
        with self._clean_env(PORT="10000", WIFITWIN_PORT="8000"):
            config = load_config()
        self.assertEqual(config["port"], 10000)
        self.assertEqual(config["host"], "0.0.0.0")

    def test_explicit_host_is_respected_with_port(self):
        with self._clean_env(PORT="10000", WIFITWIN_HOST="127.0.0.1"):
            self.assertEqual(load_config()["host"], "127.0.0.1")

    def test_local_default_without_port(self):
        with self._clean_env():
            config = load_config()
        self.assertEqual(config["port"], 8000)

    def test_invalid_port_is_rejected(self):
        with self._clean_env(PORT="abc"):
            with self.assertRaises(ValueError):
                load_config()


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class FrontendJavaScriptTests(unittest.TestCase):
    def test_all_frontend_js_parses(self):
        for script in sorted((ROOT / "web").rglob("*.js")):
            with self.subTest(script=script.name):
                result = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_api_base_resolution_rules(self):
        result = subprocess.run(["node", "--test", str(ROOT / "tests" / "js" / "api_config.test.mjs")],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_no_hardcoded_api_address_outside_resolver(self):
        for script in sorted((ROOT / "web").rglob("*.js")):
            if script.name == "api-config.js":
                continue
            text = script.read_text(encoding="utf-8")
            self.assertNotIn("'http://127.0.0.1:8000'", text, script.name)
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn('value="http://127.0.0.1:8000"', html)


if __name__ == "__main__":
    unittest.main()
