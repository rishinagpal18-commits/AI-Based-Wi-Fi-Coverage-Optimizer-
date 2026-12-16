from __future__ import annotations

import json
import unittest
from pathlib import Path

from pypdf import PdfReader
from core.site_report import _grid, generate_site_report
from services.service import ServiceError, WifiTwinService

ROOT = Path(__file__).resolve().parents[1]


class TestSiteReport(unittest.TestCase):
    def setUp(self):
        self.layout = json.loads((ROOT / "examples" / "presets" / "2bhk.json").read_text(encoding="utf-8"))

    def test_grid_rejects_bad_data(self):
        with self.assertRaises(ValueError):
            _grid({"encoding": "base64", "data": "@@@", "shape": [2, 2], "dtype": "float16"})

    def test_generator_returns_four_page_pdf(self):
        service = WifiTwinService(cache_size=0)
        prediction = service.predict({"layout": self.layout, "engine": "physics", "cell_size_m": 0.75})
        pdf = generate_site_report(self.layout, prediction)
        self.assertTrue(pdf.startswith(b"%PDF-"))
        reader = PdfReader(__import__("io").BytesIO(pdf))
        self.assertEqual(len(reader.pages), 4)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        self.assertIn("WiFi Site Report", text)
        self.assertIn("Signal Strength Heatmap", text)
        self.assertIn("Confidence and assumptions", text)
        self.assertIn("Router and coverage recommendations", text)

    def test_service_site_report_and_validation(self):
        service = WifiTwinService(cache_size=0)
        pdf = service.site_report({"layout": self.layout, "engine": "physics", "cell_size_m": 0.75})
        self.assertTrue(pdf.startswith(b"%PDF-"))
        with self.assertRaises(ServiceError) as context:
            service.site_report({"layout": self.layout, "cell_size_m": 999})
        self.assertIn(context.exception.status_code, (413, 422))

    def test_ai_without_model_uses_physics_fallback(self):
        service = WifiTwinService(cache_size=0)
        result = service.predict({"layout": self.layout, "engine": "ai", "cell_size_m": 0.75,
                                  "model_path": str(ROOT / "models" / "does-not-exist.onnx")})
        self.assertEqual(result["engine_used"], "physics_fallback")
        self.assertTrue(result.get("fallback_reasons"))


if __name__ == "__main__":
    unittest.main()
