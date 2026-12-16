from __future__ import annotations

import json
from pathlib import Path
import struct
import unittest

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "examples" / "network_comparison" / "2bhk_one_vs_two.png"
METRICS = ROOT / "benchmarks" / "network_comparison_2bhk.json"


class NetworkArtifactTests(unittest.TestCase):
    def test_2bhk_comparison_png_and_metrics_exist(self):
        data = CHART.read_bytes()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(struct.unpack(">II", data[16:24]), (1600, 940))
        self.assertGreater(len(data), 10000)
        payload = json.loads(METRICS.read_text(encoding="utf-8"))
        self.assertEqual(payload["cell_size_m"], 0.25)
        self.assertIn("one_router", payload)
        self.assertIn("two_routers", payload)
        self.assertEqual(payload["comparison_assumptions"]["two_router_channels"], [1, 6])
        for key in ("coverage_percentage", "p5_throughput_mbps", "health_score"):
            self.assertIn(key, payload["one_router"])
            self.assertIn(key, payload["two_routers"])


if __name__ == "__main__":
    unittest.main()
